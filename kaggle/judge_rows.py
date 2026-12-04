"""Print one tab-separated line per judge for kaggle/serve_judges.sh.

Fields: name model port gpu dtype util max_model_len attention_backend tp extra testbody
  extra     optional vLLM flags (quantization, trust_remote_code, extra_args), or "-"
  testbody  JSON body of the start-up test request, including the judge's request_extra
Kept out of the shell script: some bash versions mangle a heredoc inside <(...).
"""

import json
import sys

import yaml

cfg = yaml.safe_load(open(sys.argv[1]))
default_backend = cfg.get("attention_backend", "TRITON_ATTN")
for j in cfg["judges"]:
    extra = []
    if j.get("quantization"):
        extra += ["--quantization", str(j["quantization"])]
    if j.get("trust_remote_code"):
        extra += ["--trust-remote-code"]
    extra += [str(a) for a in (j.get("extra_args") or [])]
    body = {
        "model": j["model"],
        "max_tokens": 3,
        "temperature": 0,
        "messages": [{"role": "user", "content": "Answer YES or NO: is 2+2=4?"}],
        **(j.get("request_extra") or {}),
    }
    fields = [
        j["name"], j["model"], j["port"], j.get("gpu", 0), j.get("dtype", "float16"),
        j.get("gpu_memory_utilization", 0.12), j.get("max_model_len", 4096),
        j.get("attention_backend", default_backend), j.get("tensor_parallel_size", 1),
        " ".join(extra) or "-", json.dumps(body),
    ]
    print("\t".join(str(f) for f in fields))
