"""Finalize the DFI W&B run inside the trainer's Ray task."""

import logging
import os
from pathlib import Path


def _run_with_wandb(run, config):
    from verl.utils import tracking

    tracking_class = tracking.Tracking
    tracker = None

    class RetainedTracking(tracking_class):
        def __init__(self, *args, **kwargs):
            nonlocal tracker
            try:
                super().__init__(*args, **kwargs)
            finally:
                if "wandb" in getattr(self, "logger", {}):
                    tracker = self

        def log(self, data, step, backend=None):
            super().log(data, step, backend)
            if "wandb" in self.logger and (backend is None or "wandb" in backend):
                # verl logs the validation table first and metrics last. An explicit
                # step otherwise remains buffered until the next batch finishes.
                self.logger["wandb"].log({}, step=step, commit=True)

    # Hold the tracker until the task returns so its destructor cannot finish W&B first.
    tracking.Tracking = RetainedTracking
    exit_code = 1
    try:
        result = run(config)
        exit_code = 0
        return result
    finally:
        tracking.Tracking = tracking_class
        if tracker is not None:
            wandb = tracker.logger.pop("wandb")
            tracker = None
            try:
                wandb.finish(exit_code=exit_code)
            except Exception:
                if exit_code == 0:
                    raise
                logging.getLogger(__name__).exception("W&B could not finalize the failed training run")


def main():
    import hydra
    import ray
    from verl.trainer import main_ppo

    # The pinned entry point exports TaskRunner as an already decorated Ray actor.
    runner_class = main_ppo.TaskRunner.__ray_metadata__.modified_class.__ray_actor_class__

    class TaskRunner(runner_class):
        def run(self, config):
            # The sync guard uses this interval when verl omits validation step IDs.
            os.environ["TEST_FREQ"] = str(config.trainer.test_freq)
            # Ray serializes the original run method with its own trainer reference.
            # Wrap the task itself, before fit imports Tracking in this worker.
            return _run_with_wandb(super().run, config)

    config_path = str(Path(main_ppo.__file__).resolve().with_name("config"))

    @hydra.main(config_path=config_path, config_name="ppo_trainer", version_base=None)
    def launch(config):
        main_ppo.run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(TaskRunner))

    launch()


if __name__ == "__main__":
    main()
