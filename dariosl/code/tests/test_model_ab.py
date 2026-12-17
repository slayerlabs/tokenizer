"""Testy E-005 (model_ab): matematyka BPB, budzet bajtow, rozlacznosc. Czesc z torchem jest opcjonalna."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # model_ab/ nie jest w pakiecie src/, wiec dodajemy korzen repo tylko tutaj
    sys.path.insert(0, str(ROOT))

from model_ab import bpb as B  # noqa: E402
from model_ab import budget as BU  # noqa: E402
from model_ab import disjoint as DJ  # noqa: E402


def test_bpb_definition():
    # 8 bajtow, 4 tokeny po 1 bicie kazdy (ln 2 nata) -> 4 bity / 8 bajtow = 0,5
    assert B.bpb(4 * math.log(2), 8) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        B.bpb(1.0, 0)


def test_uniform_bpb_formula():
    assert B.uniform_bpb(65536, 1000, 4000) == pytest.approx(1000 * 16 / 4000)


def test_window_plan_scores_every_target_once():
    for n_ids in (2, 5, 17, 33, 100, 257):
        for ctx, stride in ((8, 4), (16, 16), (16, 1), (7, 3), (256, 128)):
            plan = B.window_plan(n_ids, ctx, stride)
            scored: list[int] = []
            for start, end, first in plan:
                assert end - start <= ctx + 1 and start < end
                scored.extend(range(max(first, start + 1), end))
                # kontekst celu poza pierwszym oknem: co najmniej ctx - stride tokenow
                if start > 0:
                    assert first - start >= ctx - stride
            assert scored == list(range(1, n_ids)), (n_ids, ctx, stride)
    assert B.window_plan(1, 8) == []


def test_lr_schedule_shape_same_for_any_step_count():
    peak = 1e-3
    # ksztalt zalezy od postepu, nie od liczby krokow
    for steps in (100, 217, 1000):
        assert B.lr_at(0.0, peak) < 1e-6
        assert B.lr_at(0.02, peak) == pytest.approx(peak)
        assert B.lr_at(1.0, peak) == pytest.approx(0.1 * peak)
        assert B.lr_at(0.5, peak) < peak
    assert B.lr_at(0.3, peak) == B.lr_at(0.3, peak)


def test_shard_order_depends_only_on_seed():
    ids = [f"shard-{i:05d}" for i in range(40)]
    assert B.shard_order(ids, 1) == B.shard_order(list(reversed(ids)), 1)
    assert B.shard_order(ids, 1) != B.shard_order(ids, 2)
    assert sorted(B.shard_order(ids, 3)) == ids


def test_equal_bytes_by_construction():
    """Ten sam zestaw shardow => te same bajty niezaleznie od tokenizera i kolejnosci ziarna."""
    shard_bytes = {f"s{i}": 1000 + i for i in range(10)}
    totals = {B.consumed_bytes(B.shard_order(list(shard_bytes), seed), shard_bytes) for seed in (1, 2, 3)}
    assert totals == {sum(shard_bytes.values())}


def test_weighted_bpb_and_missing_domain():
    per = {"pl": 1.0, "en": 2.0, "code": 3.0, "math": 4.0, "agent": 9.0}
    assert B.weighted_bpb(per, B.PROFIL_PUBLICZNE_ROWNE) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        B.weighted_bpb({"pl": 1.0}, B.PROFIL_PUBLICZNE_ROWNE)


def test_bootstrap_detects_clear_difference_and_noise():
    a = [(80.0 + (i % 5), 100) for i in range(200)]
    b = [(90.0 + (i % 5), 100) for i in range(200)]
    d, lo, hi = B.bootstrap_diff(a, b, n_boot=300)
    assert d < 0 and hi < 0  # a lepszy, przedzial calkowicie ponizej 0
    d2, lo2, hi2 = B.bootstrap_diff(a, a, n_boot=300)
    assert d2 == 0 and lo2 <= 0 <= hi2  # ta sama lista -> szum obejmuje 0


def test_budget_shape_numbers():
    s = BU.ModelShape()
    assert 29e6 < s.body_params() < 32e6  # ok. 30M bez embeddingow
    assert s.embed_params() == 65536 * 512
    s128 = BU.ModelShape(vocab=131072)
    assert s128.embed_params() == 2 * s.embed_params()
    bpt = {"pl": 4.0, "en": 4.0, "code": 4.0, "agent": 4.0, "math": 4.0}
    assert BU.tokens_per_byte(bpt) == pytest.approx(0.25)
    assert BU.run_tokens(4e9, bpt) == pytest.approx(1e9)
    # lepsza kompresja => mniej tokenow => mniej FLOPs przy tej samej liczbie bajtow
    better = {k: 5.0 for k in bpt}
    assert BU.run_flops(s, 3e9, better) < BU.run_flops(s, 3e9, bpt)


SPEC = {"domains": {"agent": {"train": [{"repo": "glaiveai/glaive-function-calling-v2", "file": "x.json"}], "eval": []},
                    "pl": {"train": [{"repo": "HuggingFaceFW/fineweb-2", "file": "data/pol_Latn/train/003_00000.parquet"}],
                           "eval": [{"repo": "HuggingFaceFW/fineweb-2", "file": "data/pol_Latn/train/000_00000.parquet"}]}}}


def test_disjoint_flags_family_and_used_file(tmp_path):
    man = {"sources": [{"repo": "glaiveai/glaive-function-calling-v2", "files": ["default/train/0000.parquet"]},
                       {"repo": "HuggingFaceFW/fineweb-2", "files": ["data/pol_Latn/train/000_00000.parquet"]}]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    probs = DJ.check_spec(SPEC, DJ.used_files([str(p)]))
    text = "\n".join(probs)
    assert "rodzina 'glaive'" in text  # inny plik, ta sama rodzina
    assert "000_00000" in text  # ten sam plik w evalu
    assert "003_00000" not in text  # niewykorzystany shard przechodzi


def test_uniform_logits_give_exact_bpb():
    """Model o zerowych wagach wyjscia daje rowne logity: strata = ln V, BPB = tokeny * log2 V / bajty."""
    torch = pytest.importorskip("torch")
    from model_ab.model import LM, Config

    cfg = Config(vocab=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg)
    with torch.no_grad():
        m.emb.weight.zero_()
    x = torch.randint(0, 64, (3, 8))
    y = torch.randint(0, 64, (3, 8))
    nll = m.loss_sum(x, y).item()
    assert nll == pytest.approx(24 * math.log(64), rel=1e-5)
    assert B.bpb(nll, 100) == pytest.approx(B.uniform_bpb(64, 24, 100), rel=1e-5)


def test_evaluate_matches_uniform(tmp_path):
    torch = pytest.importorskip("torch")
    from model_ab.evaluate import evaluate
    from model_ab.model import LM, Config
    import numpy as np

    cfg = Config(vocab=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg)
    with torch.no_grad():
        m.emb.weight.zero_()
    (tmp_path / "eval").mkdir()
    docs, flat = [], []
    for i, n in enumerate((3, 12, 30)):  # dlugosci [BOS]+tokeny: krotki, dluzszy od ctx, znacznie dluzszy
        ids = np.array([0] + list(range(1, n)), dtype=np.uint32)
        flat.append(ids)
        docs.append({"id": f"d{i}", "bytes": 10 * n, "n_ids": n})
    np.concatenate(flat).tofile(tmp_path / "eval" / "pl.bin")
    (tmp_path / "eval" / "pl.docs.json").write_text(json.dumps(docs))
    per_domain, per_doc = evaluate(m, tmp_path, ctx=8, device="cpu", stride=4)
    scored = sum(n - 1 for n in (3, 12, 30))  # kazdy token poza BOS, dokladnie raz
    assert per_domain["pl"]["tokens"] == scored
    assert per_domain["pl"]["bpb"] == pytest.approx(B.uniform_bpb(64, scored, sum(d["bytes"] for d in docs)), rel=1e-5)
    assert {d["id"] for d in per_doc} == {"d0", "d1", "d2"}


def test_evaluate_matches_direct_loss_random_init(tmp_path):
    """Losowy model: evaluate() (okna przesuwne) = bezposrednia strata dla dokumentu krotszego niz kontekst,
    a dla dlugiego dokumentu z oknem pelnym (stride = ctx) = suma strat okien liczona recznie."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from model_ab.evaluate import evaluate
    from model_ab.model import LM, Config

    torch.manual_seed(0)
    cfg = Config(vocab=50, d_model=16, n_layers=2, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg).float()
    rng = np.random.default_rng(1)
    short = np.concatenate(([0], rng.integers(1, 50, 6))).astype(np.uint32)  # 7 id, miesci sie w jednym oknie
    long_ = np.concatenate(([0], rng.integers(1, 50, 20))).astype(np.uint32)  # 21 id: okna 8+8+4 przy stride = ctx
    (tmp_path / "eval").mkdir()
    np.concatenate([short, long_]).tofile(tmp_path / "eval" / "en.bin")
    docs = [{"id": "s", "bytes": 100, "n_ids": 7}, {"id": "l", "bytes": 300, "n_ids": 21}]
    (tmp_path / "eval" / "en.docs.json").write_text(json.dumps(docs))
    _, per_doc = evaluate(m, tmp_path, ctx=8, device="cpu", stride=8)
    got = {d["id"]: d["bits"] * math.log(2) for d in per_doc}  # bity -> naty

    def direct(ids):
        x = torch.tensor(ids[:-1].astype(np.int64))[None]
        y = torch.tensor(ids[1:].astype(np.int64))[None]
        with torch.no_grad():
            return float(m.loss_sum(x, y))

    assert got["s"] == pytest.approx(direct(short), rel=1e-4)
    # dlugi: okna [0:9], [8:17], [16:21] (stride = ctx = 8): kazdy cel oceniany raz, konteksty okien niezalezne
    manual = direct(long_[0:9]) + direct(long_[8:17]) + direct(long_[16:21])
    assert got["l"] == pytest.approx(manual, rel=1e-4)


def test_build_corpus_pools_mix_eval_disjoint_and_shortfall(tmp_path):
    from model_ab import build_corpus as BC

    def mk(name, n, tag):
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as f:
            for i in range(n):
                f.write(json.dumps({"text": (f"{tag} dokument numer {i}. " * 40)}) + "\n")
        return {"path": str(p), "kind": "jsonl_local"}

    spec = {"budget_bytes": 60_000, "shard_bytes": 20_000, "eval_bytes_per_domain": 3_000, "mix": {"pl": 60, "code": 40},
            "pool_order": ["code", "pl"],
            "domains": {"pl": {"train": [mk("pl", 200, "pl")], "eval": [mk("pl", 200, "pl")], "eval_same_file_ok": True},
                        "code": {"train": [mk("code", 200, "code")], "eval": [mk("code", 200, "code")], "eval_same_file_ok": True}}}
    out = tmp_path / "c1"
    man = BC.build(spec, out, seed=3)
    assert man["n_shards"] == 3 and not man["shortfall_bytes_by_domain"]
    ev_ids = {json.loads(x)["id"] for d in ("pl", "code") for x in (out / "eval" / f"{d}.jsonl").read_text().splitlines()}
    tr_ids = {json.loads(x)["id"] for sh in (out / "train").glob("*.jsonl") for x in sh.read_text().splitlines()}
    assert ev_ids and tr_ids and not (ev_ids & tr_ids)  # eval rozlaczny z treningiem
    for sh in man["shards"]:  # mieszanka 60/40 w kazdym shardzie (+- jeden dokument)
        share = sh["bytes_by_domain"]["pl"] / sh["bytes"]
        assert 0.5 < share < 0.7
    assert BC.build(spec, tmp_path / "c2", seed=3)["shards"][0]["sha256"] == man["shards"][0]["sha256"]  # determinizm
    spec["budget_bytes"] = 10_000_000  # za duzy wzgledem puli -> blad, a nie cichy niedobor
    with pytest.raises(SystemExit):
        BC.build(spec, tmp_path / "c3", seed=3)


# ---------------------------------------------------------------- obserwowalnosc i straznicy (atrapy, bez sieci)
def _mk_status(phase="train", step=10, util=90.0, ts=0.0, **kw):
    s = {"phase": phase, "ts": ts, "gpu_util_mean": util, "active_runs": [{"run": "t/s1", "step": step}], "done_runs": 0, "guard": "ok"}
    s.update(kw)
    return s


def test_model_30m_shape_and_queue():
    s = BU.ModelShape()
    assert (s.d_model, s.n_layers, s.n_heads, s.d_ff, s.ctx) == (512, 8, 8, 1792, 2048)
    assert 29e6 < s.body_params() < 32e6  # ok. 30M ciala
    assert s.embed_params() == 65536 * 512
    emb_share = s.embed_params() / s.total_params()
    assert 0.5 < emb_share < 0.55  # przy 30M embeddingi to ok. polowa parametrow
    s128 = BU.ModelShape(vocab=131072)
    assert s128.embed_params() / s128.total_params() > 0.65
    # kolejka: kazde zadanie bierze pierwsza wolna karte, w kolejnosci listy
    span, plan = BU.queue_schedule([3.0, 3.0, 3.0, 3.0, 1.0, 1.0], 4)
    assert span == 4.0 and sum(len(p) for p in plan) == 6
    span1, _ = BU.queue_schedule([2.0, 2.0, 2.0], 1)
    assert span1 == 6.0
    # 12 rownych przebiegow na 4 kartach = 3 fale; na 8 kartach 2 fale (czas = 2, nie 1,5)
    assert BU.queue_schedule([1.0] * 12, 4)[0] == 3.0 and BU.queue_schedule([1.0] * 12, 8)[0] == 2.0


def test_real_config_matches_budget_params():
    torch = pytest.importorskip("torch")
    from model_ab.model import LM, Config

    cfg = Config(vocab=1024)
    body, total = LM(cfg).n_params()
    s = BU.ModelShape(vocab=1024)
    assert body == s.body_params() and total == s.total_params()


