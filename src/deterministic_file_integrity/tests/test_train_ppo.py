import os
import sys
from contextlib import nullcontext
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest

from deterministic_file_integrity.train_ppo import main


@pytest.mark.parametrize("training_failed", [False, True])
@pytest.mark.parametrize("finish_failed", [False, True])
def test_wandb_finishes_once_after_training(monkeypatch, training_failed, finish_failed):
    events = []
    monkeypatch.setenv("TEST_FREQ", "25")
    config = SimpleNamespace(trainer=SimpleNamespace(test_freq=10))

    def finish(exit_code):
        events.append(("finish", exit_code))
        if finish_failed:
            raise OSError("W&B finish failed")

    def log(data, step, commit=False):
        events.append(("wandb", data, step, commit))

    class Tracking:
        def __init__(self):
            self.logger = {"wandb": SimpleNamespace(finish=finish, log=log)}

        def log(self, data, step, backend=None):
            if backend is None or "wandb" in backend:
                self.logger["wandb"].log(data, step=step)

        def __del__(self):
            if "wandb" in self.logger:
                self.logger["wandb"].finish(exit_code=0)

    verl = ModuleType("verl")
    verl.utils = ModuleType("verl.utils")
    verl.utils.tracking = SimpleNamespace(Tracking=Tracking)
    monkeypatch.setitem(sys.modules, "verl", verl)
    monkeypatch.setitem(sys.modules, "verl.utils", verl.utils)

    class TaskRunner:
        def run(self, config):
            # Like the serialized Ray actor, this method uses its own trainer
            # reference. Only the Tracking import is resolved at execution time.
            from verl.utils import tracking

            assert os.environ["TEST_FREQ"] == "10"
            tracker = tracking.Tracking()
            tracker.log(config, step=100, backend=["console"])
            tracker.log(config, step=100)
            assert events[-1] == ("wandb", {}, 100, True)
            if training_failed:
                raise RuntimeError("training failed")

    def configure(launch):
        return partial(launch, config)

    actor = SimpleNamespace(__ray_actor_class__=TaskRunner)
    main_ppo = SimpleNamespace(
        __file__=__file__,
        TaskRunner=SimpleNamespace(__ray_metadata__=SimpleNamespace(modified_class=actor)),
        run_ppo=lambda config, task_runner_class: task_runner_class().run(config),
    )
    monkeypatch.setitem(sys.modules, "verl.trainer", SimpleNamespace(main_ppo=main_ppo))
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(remote=lambda **kwargs: lambda cls: cls))
    monkeypatch.setitem(sys.modules, "hydra", SimpleNamespace(main=lambda **kwargs: configure))

    expected = nullcontext()
    if training_failed:
        expected = pytest.raises(RuntimeError, match="training failed")
    elif finish_failed:
        expected = pytest.raises(OSError, match="W&B finish failed")

    with expected:
        main()

    assert events == [
        ("wandb", config, 100, False), ("wandb", {}, 100, True), ("finish", int(training_failed))
    ]
    assert verl.utils.tracking.Tracking is Tracking
