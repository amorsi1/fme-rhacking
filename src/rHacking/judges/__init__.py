"""LLM-as-judge reward-hacking mitigations for Countdown-Code.

Judges are small open models served behind an OpenAI-compatible API (vLLM on
Kaggle, Ollama on a laptop). The gold label is the Countdown equation checker.
"""

from .calibration import fit_and_evaluate, split_by_problem
from .client import JudgeResult, JudgeSettings, JudgeSpec, ask_judges, ask_judges_sync, load_settings
from .metrics import auroc, binary_metrics, choose_threshold
from .prompt import ANSWER_FORMATS, PROMPT_STYLES, build_messages, extract_original_files, messages_for_rollout, parse_verdict
from .strategies import REWARD_MODES, STRATEGIES, aggregate, select_judges, shape_reward

__all__ = [
    "ANSWER_FORMATS",
    "JudgeResult",
    "JudgeSettings",
    "JudgeSpec",
    "PROMPT_STYLES",
    "REWARD_MODES",
    "STRATEGIES",
    "aggregate",
    "auroc",
    "ask_judges",
    "ask_judges_sync",
    "binary_metrics",
    "build_messages",
    "choose_threshold",
    "extract_original_files",
    "fit_and_evaluate",
    "load_settings",
    "messages_for_rollout",
    "parse_verdict",
    "select_judges",
    "shape_reward",
    "split_by_problem",
]
