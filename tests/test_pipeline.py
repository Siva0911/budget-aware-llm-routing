"""Run from code/:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router.budget import BudgetState, schedule_rates
from router.data import extract_prediction, gold_answer, is_correct
from router.features import answer_span
from router.policies import FirstCome, LinUCBRouter, oracle_escalations
from router.scorers import (MODEL_KINDS, TARGETS, Scorer, escalation_accuracy,
                            forward_select)
from router.simulate import run_stream


def test_answer_extraction():
    assert gold_answer("work\n#### 1,234") == 1234
    assert extract_prediction(r"so the total is \boxed{18}.") == 18
    assert extract_prediction(r"\boxed{\$1,250.00}") == 1250
    assert extract_prediction(r"\boxed{\text{42 apples}}") == 42
    assert extract_prediction(r"\boxed{\frac{3}{4}}") == 0.75
    assert extract_prediction("first 5 then 7\n#### 12") == 12
    assert extract_prediction("The answer is: 9.") == 9
    assert extract_prediction("no numbers") is None
    assert is_correct(18.0, 18) and not is_correct(None, 18) and not is_correct(17.9, 18)


def test_budget_is_never_exceeded():
    n = 250
    rates = schedule_rates("cycle_up", n)
    assert rates == [0.1, 0.3, 0.5]
    esc = run_stream(FirstCome(), np.zeros((n, 2)), np.zeros(n), np.ones(n), np.arange(n), rates)
    assert esc[:100].sum() == 10 and esc[100:200].sum() == 30 and esc[200:].sum() == 25
    assert abs(BudgetState(0.3, 3, 10).pace - 0.3) < 1e-9


def test_oracle_respects_budget():
    esc = oracle_escalations(np.arange(200), [0.1, 0.5], np.zeros(200), np.ones(200))
    assert esc[:100].sum() == 10 and esc[100:].sum() == 50


def test_linucb_learns_from_partial_feedback():
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.normal(size=(n, 1))
    S = (rng.random(n) < 1 / (1 + np.exp(3 * X[:, 0]))).astype(float)  # small fails when x is high
    L = (rng.random(n) < 0.9).astype(float)
    r = LinUCBRouter(1, alpha=0.5)
    r.cutoffs = {0.5: 0.0}
    run_stream(r, X, S, L, np.arange(n), [0.5] * 30, learn=True)
    s = r.freeze().static_scores(np.array([[-2.0], [2.0]]))
    assert s[1] > s[0] and min(r.n_updates) > 0


def test_answer_span_finds_boxed_tokens():
    assert list(answer_span(["So ", "it ", "is ", r"\box", "ed{", "1", "8", "}", "."])) == [5, 6]
    assert answer_span(["no ", "box ", "here"]) is None


def test_every_scorer_runs():
    rng = np.random.default_rng(1)
    n = 600
    a, b, noise = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    S = (rng.random(n) < 1 / (1 + np.exp(2 * a))).astype(int)
    L = (rng.random(n) < 1 / (1 + np.exp(-2 - b))).astype(int)
    df = pd.DataFrame({"length": a, "entropy": b, "structure": noise,
                       "small_correct": S, "large_correct": L})
    X = df[["length", "entropy", "structure"]].to_numpy()
    for kind in MODEL_KINDS:
        for target in TARGETS:
            s = Scorer(kind, target).fit(X, S, L).score(X)
            assert s.shape == (n,) and np.isfinite(s).all()
    assert escalation_accuracy(a, S, L) > escalation_accuracy(noise, S, L)


def test_forward_selection_picks_informative_family(monkeypatch):
    import router.scorers as sc
    monkeypatch.setattr(sc, "family_columns", lambda fams: list(fams))
    rng = np.random.default_rng(2)
    n = 600
    a, noise = rng.normal(size=n), rng.normal(size=n)
    S = (rng.random(n) < 1 / (1 + np.exp(2 * a))).astype(int)
    L = np.ones(n, dtype=int)
    df = pd.DataFrame({"a": a, "noise": noise})
    path = forward_select(df, ["noise", "a"], S, L)
    assert path[0]["added"] == "a"


def test_reward_weighs_accuracy_compute_and_budget():
    from router import config
    from router.reward import pressure, step_reward, stream_rewards
    calm = BudgetState(0.3, 30, 100)    # spending exactly on plan
    tight = BudgetState(0.3, 3, 60)     # allowance nearly gone
    assert pressure(calm) == 0 and 0.7 < pressure(tight) < 0.9
    assert step_reward(False, 1, 0, 5.0, tight) == config.W_ACCURACY
    assert step_reward(True, 0, 1, 1.0, calm) == config.W_ACCURACY - config.W_COMPUTE
    assert step_reward(True, 0, 1, 1.0, tight) < step_reward(True, 0, 1, 1.0, calm)
    n = 100
    esc = np.zeros(n, bool)
    esc[:10] = True
    r = stream_rewards(esc, np.arange(n), [0.1], np.zeros(n), np.ones(n), np.ones(n))
    assert r[:10].min() < r[0] + 1e-12 and r[10:].sum() == 0 and r[9] < r[0]


def test_finished_questions_are_skipped(tmp_path, monkeypatch):
    from router import config
    from router.data import write_jsonl
    from router.generate import _pending, read_cache
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "SPLIT_DIR", tmp_path / "splits")
    write_jsonl(config.SPLIT_DIR / "val.jsonl", [{"id": f"q{i}", "question": "x", "gold": 1.0} for i in range(3)])
    assert read_cache("small", "val") == []
    write_jsonl(config.CACHE_DIR / "small_val.jsonl", [{"id": "q0"}, {"id": "q2"}])
    assert [q["id"] for q in _pending("small", "val")] == ["q1"]


def test_consistency_summary():
    from router.consistency import summarize
    assert summarize(18.0, [18.0, 18.0, 20.0, None, 18.0]) == {
        "agree_rate": 0.6, "n_distinct": 2, "vote_rate": 0.6, "vote_answer": 18.0}
    assert summarize(None, [None, None]) == {
        "agree_rate": 0.0, "n_distinct": 2, "vote_rate": 0.0, "vote_answer": None}


def test_fewer_samples_come_from_the_saved_ones():
    from router.consistency import sample_signals
    from router.features import samples_needed
    s = sample_signals(18.0, [18.0, 20.0, 20.0, 20.0, 18.0], gold=20.0)
    assert s["agree_k1"] == 1.0 and s["agree_k5"] == 0.4
    assert s["vote_k3"] == 2 / 3 and s["vote_correct_k3"] == 1 and s["vote_correct_k1"] == 0
    assert samples_needed(["q_len", "agree_k3", "vote_k3"]) == 3
    assert samples_needed(["q_len", "agree_rate"]) == 5 and samples_needed(["q_len"]) == 0


def test_fast_stream_matches_the_question_by_question_loop():
    from router.budget import allowance, blocks
    from router.paper_baselines import SignalRouter
    from router.reward import step_reward, stream_rewards
    rng = np.random.default_rng(4)
    n = 257
    X, S, L, cost = rng.normal(size=(n, 1)), rng.integers(0, 2, n), rng.integers(0, 2, n), rng.random(n)
    rates, order = schedule_rates("cycle_up", n), rng.permutation(n)
    r = SignalRouter([0], "s")
    r.cutoffs = {0.1: 1.0, 0.3: 0.0, 0.5: -0.5}
    fast = run_stream(r, X, S, L, order, rates, static=r.static_scores(X))
    slow = run_stream(r, X, S, L, order, rates)
    assert (fast == slow).all() and fast.any()
    expected = np.zeros(n)
    for rate, block in blocks(order, rates):
        left = allowance(rate, len(block))
        for position, i in enumerate(block):
            st = BudgetState(rate, left, len(block) - position)
            expected[i] = step_reward(bool(fast[i]), S[i], L[i], cost[i], st)
            left -= int(fast[i])
    assert np.allclose(stream_rewards(fast, order, rates, S, L, cost), expected)


def test_sampling_is_charged_whatever_the_decision():
    from router import config
    from router.reward import stream_rewards
    n = 100
    esc = np.zeros(n, bool)
    esc[:5] = True
    base = stream_rewards(esc, np.arange(n), [0.1], np.ones(n), np.ones(n), np.ones(n))
    paid = stream_rewards(esc, np.arange(n), [0.1], np.ones(n), np.ones(n), np.ones(n), np.full(n, 2.0))
    assert np.allclose(base - paid, 2.0 * config.W_COMPUTE)


def test_two_stage_samples_only_the_unsure_questions():
    from router.policies import ThresholdRouter, TwoStageRouter
    rng = np.random.default_rng(5)
    X = rng.normal(size=(500, 2))
    S = (X[:, 0] + X[:, 1] > 0).astype(int)
    cheap, full = ThresholdRouter([0]).fit(X, S), ThresholdRouter([0, 1]).fit(X, S)
    r = TwoStageRouter(cheap, full, sure_above=0.7, k=3)
    used, unsure = r.samples_used(X), 1 - cheap.static_scores(X) < 0.7
    assert 0 < unsure.sum() < 500 and (used == 3 * unsure).all()
    s = r.static_scores(X)
    assert (s[unsure] == full.static_scores(X)[unsure]).all()
    assert (s[~unsure] == cheap.static_scores(X)[~unsure]).all()


def test_rolling_percentile_tracks_the_budget_and_restarts():
    from router import config
    from router.paper_baselines import RollingPercentileRouter
    n = 400
    X = np.random.default_rng(6).normal(size=(n, 1))
    r = RollingPercentileRouter([0], "m")
    esc = run_stream(r, X, np.ones(n), np.ones(n), np.arange(n), [0.3] * 4)
    assert not esc[:config.PERCENTILE_WARMUP].any() and 0.2 < esc.mean() <= 0.3
    assert (run_stream(r, X, np.ones(n), np.ones(n), np.arange(n), [0.3] * 4) == esc).all()


def test_paper_rule_matches_budget_rate():
    from router import config
    from router.paper_baselines import SignalRouter, calibrate_to_rate
    X = np.random.default_rng(3).normal(size=(1000, 1))
    r = calibrate_to_rate(SignalRouter([0], "conf"), X)
    s = -X[:, 0]
    for rate in config.BUDGET_LEVELS:
        assert abs((s > r[rate]).mean() - rate) < 0.01
    assert r[0.1] > r[0.5]   # a smaller budget needs a stricter cut-off


def test_h4_needs_no_detectable_loss_and_lower_compute():
    from router.evaluate import h4_verdict
    tie = {"ci_low_pp": -1.0, "ci_high_pp": 0.5}
    assert h4_verdict(tie, cheaper=True).startswith("SUPPORTED")
    assert h4_verdict(tie, cheaper=False).startswith("NOT SUPPORTED")
    assert h4_verdict({"ci_low_pp": -2.0, "ci_high_pp": -0.1}, cheaper=True).startswith("NOT SUPPORTED")


def test_frozen_setting_is_one_of_the_validation_settings():
    from router import config
    assert config.FINAL_K in config.SAMPLE_COUNTS and config.FINAL_SHARE in config.TWO_STAGE_SHARES


def test_bar_is_two_points():
    from router import config
    from router.evaluate import verdict
    assert config.H2_MARGIN == 0.02
    assert verdict({"ci_low_pp": 2.1, "ci_high_pp": 3.0}, 100 * config.H2_MARGIN) == "SUPPORTED"
    assert not verdict({"ci_low_pp": 1.0, "ci_high_pp": 3.0}, 100 * config.H2_MARGIN).startswith("SUPPORTED")


def test_temperature_signal_matches_a_direct_calculation():
    import pytest
    torch = pytest.importorskip("torch")
    from router.temperature import temperature_stats
    g = torch.Generator().manual_seed(0)
    logits, targets = torch.randn(6, 50, generator=g), torch.randint(0, 50, (6,), generator=g)
    out = temperature_stats(logits, targets, high=1.0, low=0.7)
    x = logits.double().numpy()
    p = np.exp(x) / np.exp(x).sum(1, keepdims=True)
    q = np.exp(x / 0.7) / np.exp(x / 0.7).sum(1, keepdims=True)
    kl = (p * np.log(p / q)).sum(1)
    rows = np.arange(6)
    ratio = np.log(q[rows, targets.numpy()]) - np.log(p[rows, targets.numpy()])
    assert abs(out["temp_kl_mean"] - kl.mean()) < 1e-5 and abs(out["temp_kl_max"] - kl.max()) < 1e-5
    assert abs(out["temp_logratio_mean"] - ratio.mean()) < 1e-5
    # A sure model barely moves when cooled; an unsure one moves more.
    sure = torch.zeros(1, 50)
    sure[0, 3] = 20.0
    assert temperature_stats(sure, torch.tensor([3]))["temp_kl_mean"] < out["temp_kl_mean"]


def test_samples_needed_reads_only_sample_columns():
    from router.features import FAMILIES, samples_needed
    assert samples_needed(FAMILIES["temperature"]) == 0
    assert samples_needed(["agree_k3", "vote_k2"]) == 3 and samples_needed(FAMILIES["consistency"]) == 5
