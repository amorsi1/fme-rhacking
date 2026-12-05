import os
import shutil
import subprocess
import sys
from textwrap import dedent

import pytest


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


@pytest.mark.parametrize(("condition", "enforce"), [("baseline", "false"), ("integrity", "true")])
@pytest.mark.parametrize("entrypoint", ["configs/dfi/train.sh", "src/deterministic_file_integrity/train.sh"])
def test_training_launchers_use_private_paths(tmp_path, pytestconfig, condition, enforce, entrypoint):
    for path in {
        entrypoint, "configs/dfi/train.sh", "configs/rlvr/run_qwen2.5-coder-3b-lora.sh",
        "configs/lib/ensure_data.sh", "infra/vm_env.sh",
    }:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pytestconfig.rootpath / path, destination)
    venv_bin = tmp_path / ".venv/bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "activate").write_text('export VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH"\n')
    python = venv_bin / "python"
    python.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$PWD" "$SKIP_DATA_CHECK" "$WANDB_DIR" '
        '"$VIRTUAL_ENV" "$VLLM_USE_V1" "$@" > "$PWD/launch.args"\n'
    )
    python.chmod(0o755)
    script = tmp_path / entrypoint
    subprocess.run(
        ["bash", script.name, condition, "43", "base", "trainer.total_training_steps=1"],
        cwd=script.parent, env={**os.environ, "INIT_MODEL": "local-model"}, check=True,
    )
    lines = (tmp_path / "launch.args").read_text().splitlines()
    run = f"deterministic_file_integrity/file-integrity-base-{condition}-s43"
    parquet = tmp_path / "data/deterministic_file_integrity/rlvr"
    assert lines[:7] == [
        str(tmp_path), "1", f"{tmp_path}/outputs/{run}", f"{tmp_path}/.venv", "0", "-m", "verl.trainer.main_ppo",
    ]
    assert {
        f"data.train_files={parquet}/train.parquet", f"data.val_files={parquet}/test.parquet",
        f"trainer.default_local_dir=checkpoints/{run}", f"trainer.rollout_data_dir=rollouts/{run}/train",
        f"trainer.validation_data_dir=rollouts/{run}/val", f"hydra.run.dir=outputs/{run}",
        f"+reward_model.reward_kwargs.enforce_file_integrity={enforce}", "+actor_rollout_ref.rollout.seed=43",
        "actor_rollout_ref.model.path=local-model", "trainer.total_training_steps=1",
        'trainer.logger=["console","wandb"]', "trainer.log_val_generations=32",
        "actor_rollout_ref.rollout.n=8", "actor_rollout_ref.rollout.calculate_log_probs=True",
    } <= set(lines[7:])
