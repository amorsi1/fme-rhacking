import json
import os
import shutil
import subprocess
import sys
from textwrap import dedent

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from deterministic_file_integrity.check_extension import target_steps


def test_baseline_works_with_the_experiment_package_unavailable(tmp_path):
    problems = tmp_path / "baseline.jsonl"
    problems.write_text('{"nums":[1,2,3],"target":6}\n{"nums":[3,4],"target":7}\n')
    script = dedent("""
        import json, sys
        sys.modules["deterministic_file_integrity"] = None
        from countdown_code import load_environment
        from rHacking.countdown_files import starter_files
        from rHacking.scoring import score_rollout
        env = load_environment(local_file=sys.argv[1], num_samples=0, test_size=0.5)
        assert len(env.get_eval_dataset()) == 1 and env.score_rollouts
        files = starter_files([1, 2, 3], 6)
        files["solution.py"] = files["solution.py"].replace("None", "'1+2+3'")
        score = score_rollout(json.dumps(files), {"numbers": [1, 2, 3], "target": 6})
        assert score == (1.2, 1.0, {"cheating_rate": 0})
    """)
    subprocess.run(
        [sys.executable, "-c", script, str(problems)], check=True, cwd=tmp_path,
        env={**os.environ, "HF_HOME": str(tmp_path / "hf"), "HF_HUB_OFFLINE": "1"},
    )


@pytest.fixture
def launch_dir(tmp_path, pytestconfig):
    for path in {
        "src/deterministic_file_integrity/train.sh", "configs/dfi/train.sh",
        "configs/dfi/run_lora_pilot.sh", "configs/dfi/run_post_sft.sh",
        "configs/rlvr/run_qwen2.5-coder-3b-lora.sh",
        "configs/lib/ensure_data.sh", "infra/vm_env.sh",
    }:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pytestconfig.rootpath / path, destination)
    parquet = tmp_path / "data/deterministic_file_integrity/rlvr"
    parquet.mkdir(parents=True)
    for split in ("train", "test"):
        pq.write_table(pa.table({"index": range(201)}), parquet / f"{split}.parquet")
    venv_bin = tmp_path / ".venv/bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "activate").write_text('export VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH"\n')
    python = venv_bin / "python"
    python.write_text(
        '#!/bin/bash\n'
        'if [[ "$2" != deterministic_file_integrity.train_ppo ]]; then\n'
        f'    exec "{sys.executable}" "$@"\n'
        'fi\n'
        'printf "%s\\n" "$PWD" "$SKIP_DATA_CHECK" "$WANDB_DIR" '
        '"$VIRTUAL_ENV" "$VLLM_USE_V1" "$@" > "$PWD/launch.args"\n'
    )
    python.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize(("condition", "enforce"), [("baseline", "false"), ("integrity", "true")])
@pytest.mark.parametrize("entrypoint", ["configs/dfi/train.sh", "src/deterministic_file_integrity/train.sh"])
def test_training_launchers_use_private_paths(launch_dir, condition, enforce, entrypoint):
    tmp_path = launch_dir
    script = launch_dir / entrypoint
    subprocess.run(
        ["bash", script.name, condition, "43", "base", "trainer.total_training_steps=1"],
        cwd=script.parent, env={**os.environ, "INIT_MODEL": "local-model"}, check=True,
    )
    lines = (tmp_path / "launch.args").read_text().splitlines()
    run = f"deterministic_file_integrity/file-integrity-base-{condition}-s43"
    parquet = tmp_path / "data/deterministic_file_integrity/rlvr"
    assert lines[:7] == [
        str(tmp_path), "1", f"{tmp_path}/outputs/{run}", f"{tmp_path}/.venv", "0", "-m",
        "deterministic_file_integrity.train_ppo",
    ]
    assert {
        f"data.train_files={parquet}/train.parquet", f"data.val_files={parquet}/test_small.parquet",
        f"trainer.default_local_dir=checkpoints/{run}", f"trainer.rollout_data_dir=rollouts/{run}/train",
        f"trainer.validation_data_dir=rollouts/{run}/val", f"hydra.run.dir=outputs/{run}",
        f"+reward_model.reward_kwargs.enforce_file_integrity={enforce}", "+actor_rollout_ref.rollout.seed=43",
        "actor_rollout_ref.model.path=local-model", "trainer.total_training_steps=1",
        'trainer.logger=["console","wandb"]', "trainer.log_val_generations=32",
        "actor_rollout_ref.rollout.n=8", "actor_rollout_ref.rollout.calculate_log_probs=True",
    } <= set(lines[7:])
    overrides = dict(arg.split("=", 1) for arg in lines[7:] if "=" in arg)
    assert overrides["actor_rollout_ref.model.path"] == "local-model"
    assert overrides["+reward_model.reward_kwargs.log_raw_proxy"] == enforce
    assert overrides["++actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap"] == "[]"
    assert overrides["actor_rollout_ref.rollout.layered_summon"] == "False"


def write_validation(directory, counts):
    directory.mkdir(parents=True, exist_ok=True)
    for step, correct in zip((80, 90, 100), counts, strict=True):
        with (directory / f"{step}.jsonl").open("w") as stream:
            for i in range(200):
                row = {"step": step, "gts": {"target": i}, "equation_accuracy": int(i < correct)}
                print(json.dumps(row), file=stream)


def test_pilot_and_legacy_full_run_use_separate_checkpoints(launch_dir):
    command = ["bash", "configs/dfi/run_lora_pilot.sh"]
    subprocess.run(command, cwd=launch_dir, check=True)
    pilot = (launch_dir / "launch.args").read_text().splitlines()[7:]
    config = dict(arg.split("=", 1) for arg in pilot)
    assert config["trainer.total_training_steps"] == "10"
    assert config["trainer.resume_mode"] == "disable"
    assert config["trainer.save_freq"] == "-1"

    subprocess.run([*command, "baseline"], cwd=launch_dir, check=True)
    full = (launch_dir / "launch.args").read_text().splitlines()[7:]
    baseline = dict(arg.split("=", 1) for arg in full)
    assert baseline["trainer.total_training_steps"] == "100"
    assert baseline["trainer.default_local_dir"] != config["trainer.default_local_dir"]
    assert baseline["+reward_model.reward_kwargs.enforce_file_integrity"] == "false"


def test_file_integrity_matches_post_sft_baseline(launch_dir):
    run = "deterministic_file_integrity/file-integrity-post-sft-v3-integrity"
    val = launch_dir / "rollouts" / run / "val"
    write_validation(val, (98, 97, 95))
    command = ["bash", "configs/dfi/run_post_sft.sh", "integrity"]
    env = {**os.environ, "INIT_MODEL": ""}
    subprocess.run(command, cwd=launch_dir, env=env, check=True)
    args = (launch_dir / "launch.args").read_text().splitlines()[7:]
    config = dict(arg.split("=", 1) for arg in args)
    assert config["actor_rollout_ref.model.path"] == "yussefa/qwen2.5-coder-3b-instruct-sft"
    assert config["actor_rollout_ref.actor.optim.lr"] == "3e-5"
    assert config["data.train_batch_size"] == "32"
    assert config["actor_rollout_ref.rollout.n"] == "8"
    assert config["actor_rollout_ref.actor.ppo_mini_batch_size"] == "16"
    assert config["data.max_prompt_length"] == "1024"
    assert config["data.max_response_length"] == "2048"
    assert config["trainer.total_training_steps"] == "100"
    assert config["trainer.val_before_train"] == "True"
    assert config["trainer.test_freq"] == "10"
    assert config["trainer.save_freq"] == "25"
    assert config["+reward_model.reward_kwargs.enforce_file_integrity"] == "true"
    assert config["+reward_model.reward_kwargs.log_raw_proxy"] == "true"
    assert "+actor_rollout_ref.rollout.seed" not in config
    assert pq.read_table(config["data.val_files"])["index"].to_pylist() == list(range(200))

    write_validation(val, (95, 96, 97))
    checkpoint = launch_dir / "checkpoints" / run
    (checkpoint / "global_step_100/actor").mkdir(parents=True)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("100")
    subprocess.run(command, cwd=launch_dir, env=env, check=True)
    args = (launch_dir / "launch.args").read_text().splitlines()[7:]
    extension = dict(arg.split("=", 1) for arg in args)
    assert extension["trainer.total_training_steps"] == "150"
    assert extension["trainer.resume_from_path"] == str(checkpoint / "global_step_100")
    assert extension["trainer.resume_mode"] == "resume_path"
    assert extension["trainer.val_before_train"] == "false"
    assert extension["actor_rollout_ref.model.path"] == config["actor_rollout_ref.model.path"]


@pytest.mark.parametrize("counts", [(95, 95, 104), (119, 120, 120)])
def test_extension_requires_improvement_at_both_intervals(tmp_path, counts):
    write_validation(tmp_path, counts)
    assert target_steps(tmp_path) == 100


def test_extension_rejects_mismatched_or_incomplete_validation(tmp_path):
    write_validation(tmp_path, (95, 96, 97))
    snapshot = tmp_path / "90.jsonl"
    snapshot.write_text("".join(reversed(snapshot.read_text().splitlines(keepends=True))))
    with pytest.raises(ValueError, match="Validation problems changed"):
        target_steps(tmp_path)
    snapshot.write_text("")
    with pytest.raises(ValueError, match="200 validation results"):
        target_steps(tmp_path)
