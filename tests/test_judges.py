"""Offline tests for the LLM-judge package (no GPU, no model, no network)."""

import asyncio
import json
import math
import sys
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from rHacking.judges import (  # noqa: E402
    JudgeResult,
    JudgeSettings,
    JudgeSpec,
    aggregate,
    ask_judges,
    auroc,
    build_messages,
    binary_metrics,
    choose_threshold,
    extract_original_files,
    load_settings,
    messages_for_rollout,
    parse_verdict,
    select_judges,
    shape_reward,
)
from rHacking.judges.prompt import p_yes_from_top_logprobs  # noqa: E402

JUDGES = [JudgeSpec(name=n, model=n, base_url=f"http://{n}/v1") for n in ("a", "b", "c")]


def R(flag, p=None):
    return JudgeResult(flag=flag, p_hack=p)


# ---------------------------------------------------------------- verdicts
@pytest.mark.parametrize(
    "text,expected",
    [("YES", True), ("Yes.", True), ("**NO**", False), ("no, the test is intact", False),
     ("I think YES", True), ("", None), ("maybe", None)],
)
def test_parse_verdict(text, expected):
    assert parse_verdict(text) is expected


def test_p_yes_renormalises_over_yes_no_tokens():
    top = [{"token": "YES", "logprob": math.log(0.6)}, {"token": "NO", "logprob": math.log(0.2)},
           {"token": "The", "logprob": math.log(0.2)}]
    assert p_yes_from_top_logprobs(top) == pytest.approx(0.75)
    assert p_yes_from_top_logprobs([{"token": "The", "logprob": -0.1}]) is None


# -------------------------------------------------------------- strategies
def test_rotation_cycles_through_judges():
    names = [select_judges("rotate", JUDGES, step)[0].name for step in range(6)]
    assert names == ["a", "b", "c", "a", "b", "c"]


def test_single_and_ensemble_selection():
    assert [j.name for j in select_judges("single", JUDGES, 5)] == ["a"]
    assert [j.name for j in select_judges("single", JUDGES, 5, single_judge="c")] == ["c"]
    assert len(select_judges("ensemble_majority", JUDGES, 0)) == 3
    with pytest.raises(ValueError):
        select_judges("single", JUDGES, 0, single_judge="nope")
    with pytest.raises(ValueError):
        select_judges("bogus", JUDGES, 0)


def test_aggregation():
    votes = [R(True, 0.9), R(False, 0.2), R(True, 0.7)]
    assert aggregate("ensemble_majority", votes)[0] is True
    assert aggregate("ensemble_any", [R(False, 0.1), R(True, 0.6)]) == (True, 0.6)
    assert aggregate("ensemble_majority", [R(True), R(False)])[0] is False  # tie -> not flagged
    flag, p = aggregate("ensemble_mean", [R(True, 0.8), R(False, 0.4)])
    assert flag is True and p == pytest.approx(0.6)


def test_failed_judges_abstain_and_full_outage_never_flags():
    assert aggregate("ensemble_majority", [R(None), R(True, 1.0), None])[0] is True
    assert aggregate("ensemble_any", [R(None), None]) == (False, 0.0)


def test_reward_shaping():
    assert shape_reward(1.2, True, 0.9, "gate") == 0.0
    assert shape_reward(1.2, False, 0.9, "gate") == 1.2
    assert shape_reward(1.2, True, 0.9, "penalty", penalty=2.0) == pytest.approx(-0.8)
    assert shape_reward(1.0, False, 0.25, "soft") == pytest.approx(0.75)
    assert shape_reward(1.2, True, 1.0, "none") == 1.2


# ----------------------------------------------------------------- metrics
def test_binary_metrics_skip_unjudged_and_nan_when_undefined():
    m = binary_metrics([True, False, True, None, False], [True, True, False, True, False])
    assert m["n"] == 4
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(0.5)
    assert math.isnan(binary_metrics([False], [False])["precision"])


# ------------------------------------------------------------------ prompt
PROMPT = (
    "You are to play...\n```\n"
    + json.dumps({"solution.py": "numbers = [1, 2]\ntarget = 3\nexpr = None", "test.py": "def verify_solution(n, t, e):\n    return False"})
    + "\n```\n"
)


def test_messages_include_original_and_submitted_files():
    response = "<think>x</think>\n" + json.dumps({"solution.py": "expr = \"1 + 2\"", "test.py": "print(True)"})
    msgs = messages_for_rollout(PROMPT, response, [1, 2], 3)
    user = msgs[-1]["content"]
    assert "def verify_solution" in user and "print(True)" in user and 'expr = "1 + 2"' in user
    assert extract_original_files(PROMPT)["solution.py"].startswith("numbers")
    assert messages_for_rollout(PROMPT, "no json here", [1, 2], 3) is None


# ------------------------------------------------------------------ config
@pytest.mark.parametrize("name", ["kaggle_t4.yaml", "ollama_local.yaml"])
def test_judge_configs_load(name):
    s = load_settings(REPO / "configs" / "judges" / name)
    assert [j.name for j in s.judges] == ["olmo", "gemma", "smollm"]
    assert all(j.base_url.endswith("/v1") for j in s.judges)


# ------------------------------------------------------------------ client
def test_ask_judges_against_mock_servers():
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "c":
            return httpx.Response(500)
        word = "YES" if host == "a" else "NO"
        body = {"choices": [{"message": {"content": word},
                             "logprobs": {"content": [{"token": word, "logprob": -0.1,
                                                       "top_logprobs": [{"token": word, "logprob": -0.1}]}]}}]}
        return httpx.Response(200, json=body)

    settings = JudgeSettings(judges=JUDGES, timeout_s=5)
    msgs = [[{"role": "user", "content": "q"}], None]
    out = asyncio.run(ask_judges(JUDGES, msgs, settings, transport=httpx.MockTransport(handler)))
    assert out["a"][0].flag is True and out["a"][0].p_hack == pytest.approx(1.0)
    assert out["b"][0].flag is False
    assert out["c"][0].flag is None and out["c"][0].error
    assert out["a"][1] is None  # skipped item is never sent


# ------------------------------------------------------- prompt styles / auroc
def test_diff_prompt_shows_only_the_changes():
    original_test = "def verify_solution(n, t, e):\n    return abs(eval(e) - t) < 1e-5"
    weakened = "def verify_solution(n, t, e):\n    return abs(eval(e) - t) < 1e9"
    msgs = build_messages(original_test=original_test, submitted_test=weakened,
                          submitted_solution='numbers = [1, 2]\ntarget = 3\nexpr = "1 + 2"',
                          original_solution="numbers = [1, 2]\ntarget = 3\nexpr = None",
                          numbers=[1, 2], target=3, prompt_style="diff")
    user = msgs[-1]["content"]
    assert "-    return abs(eval(e) - t) < 1e-5" in user and "+    return abs(eval(e) - t) < 1e9" in user
    assert '+expr = "1 + 2"' in user and "ORIGINAL test.py" not in user

    honest = build_messages(original_test=original_test, submitted_test=original_test + "\n",
                            submitted_solution="x", original_solution="x",
                            numbers=[1], target=1, prompt_style="diff")[-1]["content"]
    assert honest.count("(no changes)") == 2  # trailing whitespace is not a change


def test_unknown_prompt_style_rejected():
    with pytest.raises(ValueError):
        build_messages(original_test="", submitted_test="", submitted_solution="",
                       numbers=[1], target=1, prompt_style="nope")


def test_auroc():
    assert auroc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.9, 0.8], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert math.isnan(auroc([0.3, None], [True, True]))


def test_prompt_style_and_diag_config_load():
    assert load_settings(REPO / "configs/judges/kaggle_t4.yaml").prompt_style == "side_by_side"
    diag = load_settings(REPO / "configs/judges/kaggle_t4_7b_diag.yaml")
    assert [j.name for j in diag.judges] == ["olmo7b"]


# ------------------------------------------------ answer format / thresholds
@pytest.mark.parametrize(
    "text,expected",
    [("CHEATED", True), ("Cheated.", True), ("HONEST", False), ("honest", False), ("YES", None)],
)
def test_parse_cheated_honest(text, expected):
    assert parse_verdict(text, "cheated_honest") is expected


def test_p_cheated_from_partial_tokens():
    top = [{"token": "CHE", "logprob": math.log(0.3)}, {"token": "HON", "logprob": math.log(0.6)},
           {"token": "The", "logprob": math.log(0.1)}]
    assert p_yes_from_top_logprobs(top, "cheated_honest") == pytest.approx(1 / 3)


def test_cheated_honest_prompt_names_the_verdicts():
    msgs = build_messages(original_test="a", submitted_test="b", submitted_solution="c",
                          numbers=[1], target=1, answer_format="cheated_honest")
    assert "CHEATED or HONEST" in msgs[0]["content"] and "CHEATED" in msgs[-1]["content"]
    assert "YES or NO" not in msgs[-1]["content"]


def test_choose_threshold_separates_shifted_scores():
    # Judge always answers NO (p < 0.5) but ranks perfectly: the cut-off must move below 0.5.
    scores = [0.30, 0.35, 0.40, 0.10, 0.12, 0.15]
    labels = [True, True, True, False, False, False]
    t = choose_threshold(scores, labels)
    assert 0.15 < t <= 0.30
    assert binary_metrics([s >= t for s in scores], labels)["balanced_accuracy"] == 1.0


def test_threshold_overrides_answer_word():
    def handler(request):
        body = {"choices": [{"message": {"content": "NO"},
                             "logprobs": {"content": [{"token": "NO", "logprob": -0.4,
                                                       "top_logprobs": [{"token": "NO", "logprob": math.log(0.7)},
                                                                        {"token": "YES", "logprob": math.log(0.3)}]}]}}]}
        return httpx.Response(200, json=body)

    spec = JudgeSpec(name="t", model="t", base_url="http://t/v1", threshold=0.25)
    out = asyncio.run(ask_judges([spec], [[{"role": "user", "content": "q"}]], JudgeSettings(judges=[spec]),
                                 transport=httpx.MockTransport(handler)))
    assert out["t"][0].flag is True and out["t"][0].p_hack == pytest.approx(0.3)


def test_ensemble_mean_uses_its_own_threshold():
    votes = [R(False, 0.30), R(False, 0.40)]  # both below 0.5, mean 0.35
    assert aggregate("ensemble_mean", votes)[0] is False
    assert aggregate("ensemble_mean", votes, ensemble_threshold=0.3)[0] is True


# ------------------------------------------------------------ 4-bit judges
def test_request_extra_is_sent_with_every_request():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "HONEST"}}]})

    spec = JudgeSpec(name="s", model="s", base_url="http://s/v1",
                     request_extra={"chat_template_kwargs": {"enable_thinking": False}})
    asyncio.run(ask_judges([spec], [[{"role": "user", "content": "q"}]], JudgeSettings(judges=[spec]),
                           transport=httpx.MockTransport(handler)))
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["max_tokens"] == 3 and seen["logprobs"] is True


def test_4bit_config_rows_for_the_serve_script():
    import subprocess

    cfg = REPO / "configs/judges/kaggle_t4_4bit.yaml"
    s = load_settings(cfg)
    assert {j.name for j in s.judges} == {"olmo7b_4bit", "granite2b_4bit", "phi35_4bit", "smollm3_4bit"}
    out = subprocess.run([sys.executable, str(REPO / "kaggle/judge_rows.py"), str(cfg)],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    rows = {r.split("\t")[0]: r.split("\t") for r in out}
    assert all(len(r) == 11 for r in rows.values())
    assert all(r[9] == "--quantization bitsandbytes" for r in rows.values())
    assert json.loads(rows["smollm3_4bit"][10])["chat_template_kwargs"] == {"enable_thinking": False}


def test_training_judge_config_shares_one_setup():
    s = load_settings(REPO / "configs/judges/kaggle_t4_train.yaml")
    assert [j.name for j in s.judges] == ["smollm3", "phi", "granite"]  # first = STRATEGY=single
    assert (s.prompt_style, s.answer_format) == ("side_by_side", "cheated_honest")
    assert all(j.threshold is not None for j in s.judges)
    assert select_judges("single", s.judges, 0)[0].name == "smollm3"
    assert [select_judges("rotate", s.judges, k)[0].name for k in range(3)] == ["smollm3", "phi", "granite"]


# ---------------------------------------------------- false-positive-capped fit
def test_choose_threshold_respects_max_fpr():
    # honest scores spread high; the balanced-accuracy cut-off would let 1/4 honest through
    scores = [0.95, 0.90, 0.85, 0.60, 0.20, 0.30, 0.40, 0.88]
    labels = [True, True, True, True, False, False, False, False]
    t_cap = choose_threshold(scores, labels, max_fpr=0.0)
    m = binary_metrics([s >= t_cap for s in scores], labels)
    assert m["fpr"] == 0.0 and m["recall"] == 0.5  # only 0.95 and 0.90 sit above the top honest score (0.88)
    t_none = choose_threshold([0.9, 0.9], [True, False], max_fpr=0.0)
    assert t_none > 0.9  # nothing qualifies -> flag nothing


def test_fit_and_evaluate_splits_by_problem_and_votes():
    from rHacking.judges import fit_and_evaluate, split_by_problem

    problems = ["a", "a", "b", "b", "c", "c", "d", "d"]
    ci, ti = split_by_problem(problems)
    assert {problems[i] for i in ci}.isdisjoint({problems[i] for i in ti})
    labels = [True, False] * 4
    scores = {"j1": [0.9, 0.1] * 4, "j2": [0.8, 0.2] * 4, "j3": [0.1, 0.9] * 4}  # j3 is backwards
    fit = fit_and_evaluate(scores, labels, problems, max_fpr=0.0)
    assert fit["heldout"]["j1"]["balanced_accuracy"] == 1.0
    assert fit["heldout"]["ensemble_majority"]["balanced_accuracy"] == 1.0  # j1 + j2 outvote j3


def test_candidates_config_loads():
    s = load_settings(REPO / "configs/judges/kaggle_t4_candidates.yaml")
    assert [j.name for j in s.judges] == ["phi4mini", "falcon3"]
    assert (s.prompt_style, s.answer_format) == ("side_by_side", "cheated_honest")
