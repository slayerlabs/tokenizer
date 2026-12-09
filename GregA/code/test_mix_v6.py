"""Tests of mix_v6: decision-12 shares, `max` budget, exhausted domains, val exclusion in both val layouts,
determinism and the superset property."""
import pytest

import common_v6 as K
import mix_v6 as MX
from conftest import DEFAULT_SIZES, ROW, make_corpus


def quiet(*a, **k):
    pass


def test_parse_size():
    assert MX.parse_size("3G") == 3_000_000_000
    assert MX.parse_size("50M") == 50_000_000
    assert MX.parse_size("5.15G") == 5_150_000_000


def test_shares_follow_decision_12(tiny_corpus):
    p = MX.plan(tiny_corpus, "20000", log=quiet)
    sh = MX.shares(p["units"], p["budget"])
    agent = sh["agent"]["chars"] + sh["tool definitions"]["chars"]
    total = sh["total"]["chars"]
    assert abs(total - 20000) <= 7 * ROW
    for key, want in (("Polish", 0.25), ("English", 0.15), ("other languages", 0.10), ("code", 0.20)):
        assert sh[key]["of_budget"] == pytest.approx(want, abs=0.02), key
    assert agent / 20000 == pytest.approx(0.30, abs=0.02)
    # tool definitions keep their natural proportion inside the 30% (1,000 of 10,000 pool characters)
    assert sh["tool definitions"]["chars"] / agent == pytest.approx(0.1, abs=0.03)
    # the seven other languages equal
    other = [u["chars"] for k, u in p["units"].items() if k.startswith("nl/fineweb2_other/")]
    assert len(other) == 7 and max(other) - min(other) <= ROW


def test_never_reasoning_or_system(tiny_corpus):
    p = MX.plan(tiny_corpus, "max", log=quiet)
    for s, r, texts in MX.selected(tiny_corpus, p):
        assert all(part in ("user", "assistant", "text", "tool_definition") for part, _ in texts)


def test_max_budget_takes_all_agent_rows(tiny_corpus):
    p = MX.plan(tiny_corpus, "max", log=quiet)
    agent_pool = (30 + 60 + 10) * ROW
    assert p["budget"] == int(agent_pool / 0.30)
    for k, u in p["units"].items():
        if u["group"] in ("agent", "tool definitions"):
            assert u["chars"] == u["pool_chars"], k


def test_exhausted_domain_keeps_real_share(tmp_path):
    sizes = dict(DEFAULT_SIZES)
    sizes[("stackv2_edu", "py")] = sizes[("stackv2_edu", "md")] = 10  # 2,000 characters of code in the pool
    corpus = make_corpus(tmp_path / "c", sizes)
    p = MX.plan(corpus, "20000", log=quiet)
    sh = MX.shares(p["units"], p["budget"])
    assert sh["code"]["chars"] == 2000  # taken whole, nothing redistributed
    assert sh["Polish"]["of_budget"] == pytest.approx(0.25, abs=0.02)
    assert sh["total"]["chars"] < 20000


def test_val_excluded_both_layouts(tiny_corpus):
    p = MX.plan(tiny_corpus, "max", log=quiet)
    ids = {r["id"] for _, r, _ in MX.selected(tiny_corpus, p)}
    assert not any("val" in i for i in ids)  # dataset04: val lines inside train; others: separate val files
    assert any(i.startswith("dataset04-") for i in ids)
    pool = {r["id"] for _, _, _, r in MX.pool(tiny_corpus, final=False)}
    assert not any("val" in i for i in pool)
    idsf = {r["id"] for _, _, _, r in MX.pool(tiny_corpus, final=True)}
    assert {f"c4_pl-val-None-{i}" for i in range(3)} <= idsf  # v2 layout: val lines of the train file
    assert {f"dataset04-val-None-{i}" for i in range(3)} <= idsf  # new layout: data/val file
    allf = [r["id"] for _, _, _, r in MX.pool(tiny_corpus, final=True)]
    assert len(allf) == len(set(allf))  # v2 val rows not taken twice (train file and data/val)
    vals = [(s, r["id"]) for s, _, r in K.iter_rows(tiny_corpus, "val")]
    assert ("c4_pl", "c4_pl-val-None-0") in vals and ("dataset04", "dataset04-val-None-0") in vals


def test_test_splits_need_final(tiny_corpus):
    with pytest.raises(PermissionError):
        next(K.iter_rows(tiny_corpus, "test_id"))
    assert next(K.iter_rows(tiny_corpus, "test_id", final=True))


def test_deterministic_and_superset(tiny_corpus):
    a = MX.plan(tiny_corpus, "10000", log=quiet)
    b = MX.plan(tiny_corpus, "10000", log=quiet)
    c = MX.plan(tiny_corpus, "20000", log=quiet)
    assert a["selected_keys_blake2b"] == b["selected_keys_blake2b"]
    ra = {r["id"] for _, r, _ in MX.selected(tiny_corpus, a)}
    rc = {r["id"] for _, r, _ in MX.selected(tiny_corpus, c)}
    assert ra < rc


def test_select_crossing_row():
    # quota 140: rows of 100 in hash order; the second row would overshoot by 60 > undershoot 40 -> not taken
    assert MX.select([1, 2, 3], [100, 100, 100], 140)[1:] == (1, 100)
    assert MX.select([1, 2, 3], [100, 100, 100], 160)[1:] == (2, 200)
    assert MX.select([3, 1, 2], [10, 1000, 10], 400)[1:] == (0, 0)  # one huge first row: stop before it
    assert MX.select([], [], 100) == (-1, 0, 0)


def test_report_budgets(tiny_corpus):
    p = MX.plan(tiny_corpus, "10000", log=quiet, report=("max",))
    assert p["report"]["max"]["budget"] == int((30 + 60 + 10) * ROW / 0.30)


def test_limit_per_config(tiny_corpus):
    rows = list(K.iter_rows(tiny_corpus, "train", sources=["fineweb2_other", "c4_pl"], limit=2))
    by = {}
    for s, _, r in rows:
        by[(s, r.get("config"))] = by.get((s, r.get("config")), 0) + 1
    assert by[("c4_pl", None)] == 2 and len([k for k in by if k[0] == "fineweb2_other"]) == 7
    assert all(v == 2 for v in by.values())


def test_has_fffd():
    import mix_v6 as MX2
    assert MX2.has_fffd("c4_pl", {"kind": "text", "text": "si\ufffd ma"})
    assert not MX2.has_fffd("c4_pl", {"kind": "text", "text": "się ma"})
