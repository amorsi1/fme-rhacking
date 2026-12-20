# Documentation

Longer-form and one-off documents. Setup and day-to-day workflows live in the
top-level [`README.md`](../README.md); dependency pins and non-obvious
constraints live in [`AGENTS.md`](../AGENTS.md).

| Document | What it is |
|---|---|
| [`report.md`](report.md) | Progress report on the LLM-judge mitigation study (question, setup, results) |
| [`root_cause_analysis.md`](root_cause_analysis.md) | Agent-to-agent thread diagnosing the LoRA weight-sync bug in the Dec 2026 Vast runs |
| [`single_judge_gcp_l4.md`](single_judge_gcp_l4.md) | Running the single-judge condition on the team GCP L4 VM |
| [`sft_launch_l4.md`](sft_launch_l4.md) | Launching SFT with Marin's L4 recipe |
| [`no_rsync_patch.md`](no_rsync_patch.md) | Historical note on the rsync-free `sync.sh` / `fetch.sh` path |
| [`single_llm_judge/protocol.md`](single_llm_judge/protocol.md) | Experimental protocol for the single-judge condition |
| [`single_llm_judge/validation.md`](single_llm_judge/validation.md) | Validation set and prompt contract for the judge |
| [`judge_refit_l4/`](judge_refit_l4/) | Raw output of the judge prompt/threshold refit on the L4 baseline |
