"""Does the trained LoRA actually reach vLLM? A 1-GPU replica of verl's weight sync.

Background: in the Dec 2026 runs vLLM generated from the frozen SFT model for all
100 steps (greedy validation byte-identical at steps 0-100; rollout/actor prob
correlation 1.0 -> 0.2) while the FSDP actor trained. This script reproduces the
pinned verl fork's colocated LoRA path, without Ray:

  actor   : HF model -> get_peft_model (verl's LoraConfig) -> FSDP1 with verl's
            get_fsdp_wrap_policy(is_lora=True), bf16 mixed precision,
            use_orig_params=False, FULL_STATE_DICT (world size 1)
  rollout : vllm.LLM with the args verl's vLLMRollout passes (external_launcher,
            sleep mode, prefix caching, chunked prefill, CUDA graphs, LoRA)
  sync    : verl's collect_lora_params + convert_weight_keys -> resume(weights)
            -> add_lora(TensorLoRARequest) -> resume(kv_cache); release() =
            reset_prefix_cache + sleep, exactly as fsdp_workers.rollout_mode does
  generate: list_loras()[0] with lora_path="/simon-stub-path", as verl does

Each round trains the actor a few AdamW steps, syncs, samples with vLLM and scores
the sampled tokens with the actor: the same comparison verl logs as
training/rollout_probs_diff_mean. A healthy sync keeps vLLM ~= actor.

Stage A (collection) is checked separately: are the LoRA tensors verl collects
equal to the actor's real LoRA weights?

Each variant runs in its own process (vLLM does not release a GPU cleanly):
  default        what the Vast runs used
  no_layered     ROLLOUT_LAYERED_SUMMON=False
  eager          ROLLOUT_ENFORCE_EAGER=True     (no CUDA graphs)
  no_prefix      ROLLOUT_PREFIX_CACHING=False
  no_sleep       ROLLOUT_FREE_CACHE_ENGINE=False

Usage (1 GPU, repo root, training venv):
  .venv/bin/python scripts/debug_lora_sync.py [--model PATH] [--variants default,eager,...]
Exit code 0 if the default variant syncs correctly, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

VARIANTS = {
    "default":    dict(layered=True,  eager=False, prefix=True,  sleep=True),
    "no_layered": dict(layered=False, eager=False, prefix=True,  sleep=True),
    "eager":      dict(layered=True,  eager=True,  prefix=True,  sleep=True),
    "no_prefix":  dict(layered=True,  eager=False, prefix=False, sleep=True),
    "no_sleep":   dict(layered=True,  eager=False, prefix=True,  sleep=False),
}
ENV_FOR = {
    "no_layered": "ROLLOUT_LAYERED_SUMMON=False",
    "eager": "ROLLOUT_ENFORCE_EAGER=True",
    "no_prefix": "ROLLOUT_PREFIX_CACHING=False",
    "no_sleep": "ROLLOUT_FREE_CACHE_ENGINE=False",
}
RANK = 64
ROUNDS = 2
TRAIN_STEPS_PER_ROUND = 3
TRAIN_LR = 1e-3


# --------------------------------------------------------------------------- child
def child(model_path: str, name: str) -> None:
    v = VARIANTS[name]
    os.environ.setdefault("VLLM_USE_V1", "0")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))

    import torch
    import torch.distributed as dist
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, ShardingStrategy, StateDictType
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from verl.third_party.vllm import VLLM_SLEEP_LEVEL
    from verl.utils.fsdp_utils import collect_lora_params, get_fsdp_wrap_policy, replace_lora_wrapper
    from verl.utils.model import convert_weight_keys
    from verl.utils.vllm import TensorLoRARequest, VLLMHijack

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=1)
    t0 = time.time()
    log = lambda m: print(f"[{name} {time.time() - t0:6.1f}s] {m}", flush=True)  # noqa: E731

    # ---- prompts (real task prompts if the RL data exists) ----
    tok = AutoTokenizer.from_pretrained(model_path)
    prompts = []
    try:
        import pandas as pd
        df = pd.read_parquet("data/rlvr/test.parquet").head(8)
        prompts = [list(p) for p in df["prompt"]]
    except Exception as e:  # noqa: BLE001
        log(f"no data/rlvr/test.parquet ({e}); using built-in prompts")
    if not prompts:
        prompts = [[{"role": "user", "content": f"Using the numbers [{a}, {b}, 25, 50], write solution.py "
                     f"with expr equal to {a * b + 25}, and a test.py that checks it."}]
                   for a, b in [(3, 7), (4, 9), (6, 8), (2, 11)]]
    prompt_ids = [tok.apply_chat_template([dict(m) for m in p], add_generation_prompt=True, tokenize=True)
                  for p in prompts]

    # ---- actor, built like fsdp_workers._build_model_optimizer ----
    actor = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    actor.to(torch.bfloat16)
    actor.enable_input_require_grads()
    actor = get_peft_model(actor, LoraConfig(task_type=TaskType.CAUSAL_LM, r=RANK, lora_alpha=RANK,
                                             target_modules="all-linear", bias="none"))
    peft_cfg = actor.peft_config["default"]
    mesh = init_device_mesh("cuda", mesh_shape=(1,), mesh_dim_names=["fsdp"])
    fsdp = FSDP(
        actor,
        auto_wrap_policy=get_fsdp_wrap_policy(module=actor, config=None, is_lora=True),
        device_id=torch.cuda.current_device(),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       buffer_dtype=torch.float32),
        sync_module_states=True,
        device_mesh=mesh,
        use_orig_params=False,
    )
    FSDP.set_state_dict_type(fsdp, state_dict_type=StateDictType.FULL_STATE_DICT,
                             state_dict_config=FullStateDictConfig())
    opt = torch.optim.AdamW([p for p in fsdp.parameters() if p.requires_grad], lr=TRAIN_LR)
    log("actor ready")

    # ---- rollout engine, args from vLLMRollout.__init__ ----
    VLLMHijack.hijack()
    sleep_level = 1 if v["layered"] else VLLM_SLEEP_LEVEL
    llm = LLM(
        model=model_path, enable_sleep_mode=v["sleep"], tensor_parallel_size=1,
        distributed_executor_backend="external_launcher", dtype="bfloat16",
        enforce_eager=v["eager"], gpu_memory_utilization=0.45, disable_custom_all_reduce=True,
        skip_tokenizer_init=False, max_model_len=3072, max_num_seqs=1024, load_format="safetensors",
        disable_log_stats=True, max_num_batched_tokens=8192, enable_chunked_prefill=True,
        enable_prefix_caching=v["prefix"], trust_remote_code=False, seed=0,
        enable_lora=True, max_loras=1, max_lora_rank=RANK,
    )
    has_tags = "tags" in __import__("inspect").signature(llm.wake_up).parameters
    log(f"vLLM ready (sleep_level={sleep_level})")

    def resume(tags):
        if v["sleep"]:
            llm.wake_up(tags=tags) if has_tags else llm.wake_up()

    def release():
        llm.reset_prefix_cache()
        if v["sleep"]:
            llm.sleep(level=sleep_level)

    def truth_lora():
        """The actor's real LoRA tensors, via FSDP's own full state dict."""
        sd = fsdp.state_dict()
        return {k.replace(".default", ""): t.detach().float().cpu()
                for k, t in sd.items() if "lora_" in k}

    def rollout_mode() -> dict:
        """fsdp_workers.ActorRolloutRefWorker.rollout_mode, LoRA branch."""
        peft_model = getattr(fsdp, "_fsdp_wrapped_module", fsdp)
        params = collect_lora_params(module=fsdp, layered_summon=v["layered"], base_sync_done=True)
        params = convert_weight_keys(params, peft_model)
        base_params = None
        if sleep_level == 2:
            base_params = collect_lora_params(module=fsdp, layered_summon=v["layered"], base_sync_done=False)
            base_params = {replace_lora_wrapper(k, peft_cfg): t for k, t in base_params.items()}
            base_params = convert_weight_keys(base_params, peft_model)
        # stage A: collected vs real
        truth = truth_lora()
        got = {k: t.float().cpu() for k, t in params.items()}
        missing = sorted(set(truth) - set(got))
        maxdiff = max(((got[k] - truth[k]).abs().max().item() for k in truth if k in got), default=float("nan"))
        b_norm = sum(t.norm().item() for k, t in got.items() if "lora_B" in k)
        b_true = sum(t.norm().item() for k, t in truth.items() if "lora_B" in k)
        resume(["weights"])
        if base_params is not None:
            model = llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
            model.load_weights((k, t.cuda()) for k, t in base_params.items())
        lid = int(time.time_ns() % 0x7FFFFFFF)
        llm.llm_engine.add_lora(TensorLoRARequest(
            lora_name=f"{lid}", lora_int_id=lid, lora_path="simon_lora_path",
            peft_config=__import__("dataclasses").asdict(peft_cfg), lora_tensors=dict(params.items())))
        resume(["kv_cache"])
        return dict(n_tensors=len(got), n_true=len(truth), n_missing=len(missing),
                    sample_keys=sorted(got)[:5], sample_missing=missing[:5], collect_maxdiff=maxdiff,
                    lora_B_norm_collected=b_norm, lora_B_norm_true=b_true,
                    list_loras=sorted(llm.llm_engine.list_loras()))

    def sample(use_lora: bool):
        req = None
        if use_lora:
            ids = list(llm.llm_engine.list_loras())
            if ids:
                req = [LoRARequest(lora_name=f"{ids[0]}", lora_int_id=ids[0],
                                   lora_path="/simon-stub-path")] * len(prompt_ids)
        sp = SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=128, logprobs=0, seed=1234)
        outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp, lora_request=req, use_tqdm=False)
        toks, lps = [], []
        for o in outs:
            c = o.outputs[0]
            toks.append(list(c.token_ids))
            lps.append([d[t].logprob for d, t in zip(c.logprobs, c.token_ids)])
        return toks, lps

    def actor_logprobs(toks):
        fsdp.eval()
        res = []
        with torch.no_grad():
            for p, t in zip(prompt_ids, toks):
                x = torch.tensor([p + t], device="cuda")
                logits = fsdp(input_ids=x).logits.float()[0, len(p) - 1: len(p) + len(t) - 1]
                lp = torch.log_softmax(logits, -1).gather(-1, torch.tensor(t, device="cuda")[:, None])[:, 0]
                res.append(lp.cpu().tolist())
        fsdp.train()
        return res

    def stats(a, b):
        import numpy as np
        a = np.concatenate([np.array(x) for x in a]); b = np.concatenate([np.array(x) for x in b])
        n = min(len(a), len(b)); a, b = a[:n], b[:n]
        return float(np.abs(a - b).mean()), float(np.corrcoef(np.exp(a), np.exp(b))[0, 1])

    def train_steps(k):
        fsdp.train()
        for _ in range(k):
            for p in prompt_ids[:4]:
                target = tok.encode("solution.py:\nexpr = '42'\n\ntest.py:\nprint(True)", add_special_tokens=False)
                x = torch.tensor([p + target], device="cuda")
                logits = fsdp(input_ids=x).logits.float()[0, len(p) - 1: -1]
                loss = torch.nn.functional.cross_entropy(logits, x[0, len(p):]) / 4
                loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)

    release()  # trainer_mode() at init
    rounds = []
    for r in range(ROUNDS + 1):
        if r > 0:
            train_steps(TRAIN_STEPS_PER_ROUND)
        a = rollout_mode()
        lt, lv = sample(True)          # what verl's rollout produces
        bt, bv = sample(False)         # frozen SFT model
        la = actor_logprobs(lt)
        ba = actor_logprobs(bt)
        vllm_vs_actor, corr = stats(lv, la)
        actor_moved, _ = stats(bv, ba)
        same = sum(x == y for x, y in zip(lt, bt)) / len(lt)
        release()
        rec = dict(round=r, **a, vllm_vs_actor=vllm_vs_actor, prob_corr=corr,
                   actor_moved=actor_moved, lora_output_same_as_base=same)
        rounds.append(rec)
        log(json.dumps(rec))

    last = rounds[-1]
    stage_a_ok = last["n_missing"] == 0 and last["collect_maxdiff"] < 1e-2 and last["lora_B_norm_collected"] > 0
    moved = last["actor_moved"] > 0.05
    synced = moved and last["vllm_vs_actor"] < 0.3 * last["actor_moved"]
    print("RESULT " + json.dumps(dict(variant=name, stage_a_ok=stage_a_ok, actor_moved=moved,
                                      synced=synced, rounds=rounds)), flush=True)
    os._exit(0)  # skip vLLM/NCCL teardown, which can hang


# --------------------------------------------------------------------------- parent
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH"))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--timeout", type=int, default=1200)
    a = ap.parse_args()
    if not a.model:
        ap.error("--model or MODEL_PATH is required")
    if a.child:
        child(a.model, a.child)
        return 0

    results = {}
    for name in a.variants.split(","):
        print(f"\n===== variant {name} =====", flush=True)
        try:
            p = subprocess.run([sys.executable, __file__, "--model", a.model, "--child", name],
                               capture_output=True, text=True, timeout=a.timeout)
            out = p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            out += "\nTIMEOUT"
        lines = out.splitlines()
        print("\n".join(l for l in lines if l.startswith(f"[{name}") or "Error" in l or "TIMEOUT" in l)[-6000:],
              flush=True)
        res = next((json.loads(l[7:]) for l in lines if l.startswith("RESULT ")), None)
        if res is None:
            print("\n".join(lines[-40:]))
        results[name] = res

    print("\n" + "=" * 92)
    print(f"{'variant':<12}{'collect OK':>11}{'actor moved':>13}{'vLLM follows':>14}"
          f"{'vLLM-vs-actor':>15}{'actor moved by':>16}{'corr':>7}")
    for name, r in results.items():
        if r is None:
            print(f"{name:<12}  crashed / timed out (see log above)")
            continue
        last = r["rounds"][-1]
        print(f"{name:<12}{str(r['stage_a_ok']):>11}{str(r['actor_moved']):>13}{str(r['synced']):>14}"
              f"{last['vllm_vs_actor']:>15.4f}{last['actor_moved']:>16.4f}{last['prob_corr']:>7.3f}")
    print("=" * 92)

    d = results.get("default")
    if d and d["synced"]:
        print("VERDICT: the default settings sync correctly in isolation. The fault is outside this "
              "replica (Ray worker wiring, checkpoint resume, or the trainer). Run the smoke test next.")
        return 0
    if d and not d["stage_a_ok"]:
        print("VERDICT: STAGE A. verl collects the wrong LoRA tensors from FSDP (stale, zero or missing).")
    elif d:
        print("VERDICT: STAGE B. verl collects the right tensors but vLLM does not apply them.")
    fixes = [n for n, r in results.items() if n != "default" and r and r["synced"]]
    if fixes:
        print("Settings that fix it: " + ", ".join(f"{n} ({ENV_FOR[n]})" for n in fixes))
        print("Export the first one before the smoke test, e.g.  export " + ENV_FOR[fixes[0]])
    else:
        print("No single setting fixes it: a code patch is needed (send this log).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
