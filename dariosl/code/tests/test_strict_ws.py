"""Testy --strict-ws (etap 2 odrzuca superwordy z nowa linia, wciec i 2+ spacjami), pola siatki strict_ws i sample_seed."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tokenizer_lab import bgates, fetch_eval7 as fe, superbpe as sb
from test_grid import GRIDS, ROOT, load_orch  # noqa: F401


def ws_text(n_lines: int, seed: int) -> str:
    rng = random.Random(seed)
    words = ["def", "return", "self", "token", "value", "if", "else", "x", "y", "zażółć"]
    lines = []
    for _ in range(n_lines):
        ind = " " * rng.choice([0, 4, 8])
        lines.append(ind + " ".join(rng.choice(words) for _ in range(rng.randint(2, 6))))
        if rng.random() < 0.4:
            lines.append(rng.choice(["", "    ", "        ", "  ", "\t"]))
        if rng.random() < 0.2:
            lines.append("a  b   c")
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("sw") / "train_en_a.txt"
    p.write_text(ws_text(5000, 1), encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def special(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("swsp") / "special.json"
    p.write_text(json.dumps({"block_size": 16, "named": ["<|eot|>", "<|im_start|>", "<|im_end|>"]}))
    return p


def build(tmp_path_factory, name, corpus, special, *extra) -> Path:
    out = tmp_path_factory.mktemp(name)
    assert sb.main(["--input", str(corpus), "--special-tokens", str(special), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "900", "--allow-short", *extra]) == 0
    return out


def superword_texts(out: Path) -> list[str]:
    cfg = json.loads((out / "config.json").read_text())
    tok = json.loads((out / "tokenizer.json").read_text())
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in tok["model"]["merges"]]
    u2b = {v: k for k, v in sb.bytes_to_unicode().items()}
    return [bytes(u2b[c] for c in a + b).decode("utf-8", errors="replace") for a, b in merges[cfg["n_base_merges"]:]]


def test_bez_flagi_powstaja_naruszenia_a_z_flaga_zero(tmp_path_factory, corpus, special):
    plain = build(tmp_path_factory, "plain", corpus, special)
    strict = build(tmp_path_factory, "strict", corpus, special, "--strict-ws")
    assert any(bgates.strict_ws_violation(t) for t in superword_texts(plain))  # test ma sens: bez flagi sa naruszenia
    texts = superword_texts(strict)
    assert texts and not [t for t in texts if bgates.strict_ws_violation(t)]
    assert json.loads((strict / "config.json").read_text())["strict_ws"] is True
    assert json.loads((plain / "config.json").read_text())["strict_ws"] is False
    res = bgates.check(strict / "tokenizer.json")
    assert res["superwords"]["strict_counts_incl_whitespace_only"] == {"newline": 0, "indent": 0, "two_spaces": 0}


def test_zagniezdzony_dziedziczy_strict_ws_po_rodzicu(tmp_path_factory, corpus, special):
    parent = build(tmp_path_factory, "par", corpus, special, "--strict-ws")
    out = tmp_path_factory.mktemp("child")
    assert sb.main(["--input", str(corpus), "--special-tokens", str(special), "--output", str(out), "--total-vocab", "1100",
                    "--nest-from", str(parent), "--allow-short"]) == 0
    assert json.loads((out / "config.json").read_text())["strict_ws"] is True
    assert not [t for t in superword_texts(out) if bgates.strict_ws_violation(t)]


def test_predykat_zgodny_z_licznikami_bgates():
    for t in ("a\nb", "\n   x", " \n \n", "a  b", "a b c", "x\ty"):
        got = bgates.strict_ws_violation(t)
        want = bool(bgates.NEWLINE_INDENT_STRICT.search(t) or bgates.TWO_SPACES.search(t) or "\n" in t or "\r" in t)
        assert got == want


def _orch(monkeypatch, tmp_path, variants):
    base = json.loads((ROOT / "remote" / "grid_r1.json").read_text(encoding="utf-8"))
    base["variants"] = variants(base["variants"][0])
    grid = tmp_path / "g.json"
    grid.write_text(json.dumps(base))
    o = load_orch(monkeypatch, tmp_path, grid)
    cmds: list[str] = []

    def fake_run(cmd, log, **kw):
        cmds.append(" ".join(str(x) for x in cmd))
        if "superbpe" in cmds[-1]:
            tok = Path(str(cmd[cmd.index("--output") + 1]))
            tok.mkdir(parents=True, exist_ok=True)
            (tok / "config.json").write_text(json.dumps({"tokenizer_json_sha256": "0" * 64}))
        return 0

    monkeypatch.setattr(o, "run", fake_run)
    monkeypatch.setattr(o, "measure", lambda *a, **k: None)
    monkeypatch.setattr(o, "try_analyses", lambda: None)
    monkeypatch.setattr(o, "cleanup_mix", lambda *a, **k: None)
    return o, cmds


def test_siatka_strict_ws_idzie_do_treningu_i_bgates_i_jest_dziedziczone(monkeypatch, tmp_path):
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [
        {**v, "name": "A", "strict_ws": True}, {**v, "name": "B", "nest_from": "A", "total_vocab": 131072}, {**v, "name": "C"}])
    a, b, c = o.variants
    assert a["strict_ws"] is True and b["strict_ws"] is True and not c.get("strict_ws")
    (tmp_path / "mix").mkdir()
    (tmp_path / "mix" / "_mix.json").write_text("{}")  # mieszanka gotowa, krok mix pominiety
    monkeypatch.setattr(type(o), "mix_dir_for", lambda self, v: tmp_path / "mix")
    o.build(a)
    assert "--strict-ws" in next(x for x in cmds if "superbpe" in x)
    assert "--strict" in next(x for x in cmds if "bgates" in x).split()
    cmds.clear()
    o.build(c)
    assert "--strict-ws" not in next(x for x in cmds if "superbpe" in x)
    assert "--strict" not in next(x for x in cmds if "bgates" in x).split()


def test_siatka_sample_seed_idzie_do_komendy_mix(monkeypatch, tmp_path):
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [{**v, "name": "A", "sample_seed": 5}, {**v, "name": "B"}])
    o.build(o.variants[0])
    assert "--sample-seed 5" in next(x for x in cmds if "fetch_eval7" in x)
    cmds.clear()
    o.build(o.variants[1])
    assert "--sample-seed" not in next(x for x in cmds if "fetch_eval7" in x)


def _pool(tmp_path):
    k0, pool = tmp_path / "k0", tmp_path / "pool"
    k0.mkdir(); pool.mkdir()
    rng = random.Random(0)
    for g in fe.OLD_GROUPS.values():
        for n in g:
            (k0 / f"{n}.txt").write_text("".join(f"{n} linia {rng.random()}\n" for _ in range(4000)))
    for c in fe.components():
        (pool / f"{c.pool_name}.txt").write_text("".join(f"{c.name} wiersz {rng.random()}\n" for _ in range(4000)))
    return k0, pool


def test_sample_seed_domyslnie_bit_w_bit_jak_prefiks(tmp_path):
    k0, pool = _pool(tmp_path)
    mix = {"eu": 10, "chat": 5, "notation": 10}
    a = fe.run_mix("A", mix, 1.0, k0, pool, tmp_path / "A")
    b = fe.run_mix("B", mix, 1.0, k0, pool, tmp_path / "B", sample_seed=None)
    z = fe.run_mix("Z", mix, 1.0, k0, pool, tmp_path / "Z", sample_seed=0)
    for n, f in a["files"].items():
        assert f["sha256"] == b["files"][n]["sha256"] == z["files"][n]["sha256"]
    assert "sample_seed" not in a


def test_sample_seed_zmienia_dokumenty_ale_nie_udzialy(tmp_path):
    k0, pool = _pool(tmp_path)
    mix = {"eu": 10, "chat": 5, "notation": 10}
    a = fe.run_mix("A", mix, 1.0, k0, pool, tmp_path / "A")
    s = fe.run_mix("S", mix, 1.0, k0, pool, tmp_path / "S", sample_seed=2)
    s2 = fe.run_mix("S2", mix, 1.0, k0, pool, tmp_path / "S2", sample_seed=2)
    assert s["share_pct_actual"] == pytest.approx(a["share_pct_actual"], abs=0.2)
    assert s["sample_seed"] == 2
    differ = 0
    for n, f in s["files"].items():
        assert f["sha256"] == s2["files"][n]["sha256"]  # deterministyczne
        assert abs(f["bytes"] - a["files"][n]["bytes"]) < 200  # ten sam rozmiar do konca linii
        txt = (tmp_path / "S" / f"{n}.txt").read_bytes()
        assert txt.endswith(b"\n") and txt.count(b"\n") > 0
        differ += f["sha256"] != a["files"][n]["sha256"]
    assert differ >= len(s["files"]) // 2


def test_cut_window_zawija_i_konczy_na_koncu_linii(tmp_path):
    src = tmp_path / "s.txt"
    src.write_bytes(b"".join(b"linia %03d\n" % i for i in range(50)))
    for seed in range(8):
        dst = tmp_path / f"d{seed}.txt"
        n = fe.cut_window(src, dst, 200, seed, "k")
        data = dst.read_bytes()
        assert n == len(data) >= 200 and data.endswith(b"\n")
        assert all(l.startswith(b"linia ") for l in data.splitlines())


# ---------------------------------------------------------------- tryb nlruns

def nl_text(n: int, seed: int) -> str:
    rng = random.Random(seed)
    words = ["alfa", "beta", "gamma", "delta", "zażółć", "token"]
    out = []
    for _ in range(n):
        out.append(" ".join(rng.choice(words) for _ in range(rng.randint(2, 5))) + rng.choice(["\n\n", "\n\n\n", "\r\n\r\n", "\n    \n", "\n", "\n  x\n"]))
    return "".join(out)


@pytest.fixture(scope="module")
def nlcorpus(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("nl") / "train_en_a.txt"
    p.write_text(nl_text(6000, 3), encoding="utf-8")
    return p


def test_predykat_nlruns():
    for t in ("\n\n", "\n\n\n", "\r\n\r\n", "\r\n", "\n\r"):
        assert bgates.strict_ws_violation(t) and not bgates.strict_ws_violation(t, allow_nlruns=True)
    for t in ("\n", "\r", "\n    \n", "\n \n", "a\n\n", "\n\nx", "\n\n ", "  ", "a  b", "\n\t"):
        assert bgates.strict_ws_violation(t, allow_nlruns=True) == bgates.strict_ws_violation(t)
    assert bgates.strict_ws_violation("\n", True)  # pojedyncza nowa linia nadal zabroniona


def test_tryb_nlruns_wpuszcza_czyste_nowe_linie_a_reszte_blokuje(tmp_path_factory, nlcorpus, special):
    letter = build(tmp_path_factory, "nll", nlcorpus, special, "--strict-ws")
    nlr = build(tmp_path_factory, "nlr", nlcorpus, special, "--strict-ws", "--strict-ws-mode", "nlruns")
    lt, nt = superword_texts(letter), superword_texts(nlr)
    assert not [t for t in lt if bgates.strict_ws_violation(t)]
    assert not [t for t in nt if bgates.strict_ws_violation(t, allow_nlruns=True)]
    assert [t for t in nt if bgates.is_nl_run(t)]  # test ma sens: pojawily sie czyste ciagi nowych linii
    assert not [t for t in lt if bgates.is_nl_run(t)]
    assert not [t for t in nt if "\n    \n" in t or bgates.NEWLINE_INDENT_STRICT.search(t) or bgates.TWO_SPACES.search(t)]
    cfg = json.loads((nlr / "config.json").read_text())
    assert cfg["strict_ws"] is True and cfg["strict_ws_mode"] == "nlruns"
    assert json.loads((letter / "config.json").read_text())["strict_ws_mode"] == "letter"
    res = bgates.check(nlr / "tokenizer.json", allow_nlruns=True)
    sw = res["superwords"]
    assert sw["nl_run_superwords"] >= 1
    assert sum(sw["strict_counts_allowing_nlruns"].values()) == 0
    assert sw["strict_counts_incl_whitespace_only"]["newline"] >= sw["nl_run_superwords"]  # litera zasady nadal raportowana


def test_mode_sam_wlacza_filtr_i_domyslnie_letter_bit_w_bit(tmp_path_factory, nlcorpus, special):
    a = build(tmp_path_factory, "a1", nlcorpus, special, "--strict-ws")
    b = build(tmp_path_factory, "a2", nlcorpus, special, "--strict-ws-mode", "letter")
    assert (a / "tokenizer.json").read_bytes() == (b / "tokenizer.json").read_bytes()
    c = build(tmp_path_factory, "a3", nlcorpus, special, "--strict-ws-mode", "nlruns")
    assert json.loads((c / "config.json").read_text())["strict_ws"] is True


def test_zagniezdzony_dziedziczy_tryb_nlruns(tmp_path_factory, nlcorpus, special):
    parent = build(tmp_path_factory, "np", nlcorpus, special, "--strict-ws", "--strict-ws-mode", "nlruns")
    out = tmp_path_factory.mktemp("nchild")
    assert sb.main(["--input", str(nlcorpus), "--special-tokens", str(special), "--output", str(out), "--total-vocab", "1100",
                    "--nest-from", str(parent), "--allow-short"]) == 0
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["strict_ws"] is True and cfg["strict_ws_mode"] == "nlruns"
    assert not [t for t in superword_texts(out) if bgates.strict_ws_violation(t, allow_nlruns=True)]


def test_bgates_cli_strict_allow_nlruns(tmp_path_factory, nlcorpus, special):
    nlr = build(tmp_path_factory, "bg", nlcorpus, special, "--strict-ws-mode", "nlruns")
    plain = build(tmp_path_factory, "bg0", nlcorpus, special)
    assert bgates.check(nlr / "tokenizer.json")["superwords"]["nl_run_superwords"] >= 1
    # --strict liczy tez bazowe tokeny (b2_strict), wiec porownujemy tylko sume licznikow superwordow wg wybranego trybu
    assert bgates.main([str(nlr / "tokenizer.json"), "--strict", "--strict-allow-nlruns"]) in (0, 1)
    res_plain = bgates.check(plain / "tokenizer.json")["superwords"]
    assert sum(res_plain["strict_counts_allowing_nlruns"].values()) <= sum(res_plain["strict_counts_incl_whitespace_only"].values())


def test_siatka_nlruns_flagi_i_dziedziczenie(monkeypatch, tmp_path):
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [
        {**v, "name": "A", "strict_ws": "nlruns"}, {**v, "name": "B", "nest_from": "A", "total_vocab": 131072},
        {**v, "name": "C", "strict_ws": True}])
    a, b, c = o.variants
    assert a["strict_ws"] == "nlruns" and b["strict_ws"] == "nlruns" and c["strict_ws"] is True
    (tmp_path / "mix").mkdir()
    (tmp_path / "mix" / "_mix.json").write_text("{}")
    monkeypatch.setattr(type(o), "mix_dir_for", lambda self, v: tmp_path / "mix")
    o.build(a)
    sup = next(x for x in cmds if "superbpe" in x)
    assert "--strict-ws " in sup + " " and "--strict-ws-mode nlruns" in sup
    bg = next(x for x in cmds if "bgates" in x).split()
    assert "--strict" in bg and "--strict-allow-nlruns" in bg
    cmds.clear()
    o.build(c)
    assert "--strict-ws-mode" not in next(x for x in cmds if "superbpe" in x)
    assert "--strict-allow-nlruns" not in next(x for x in cmds if "bgates" in x).split()


# ---------------------------------------------------------------- base_ratio

def test_base_ratio_domyslnie_bit_w_bit_i_override_zmienia_udzialy(tmp_path):
    mix = {"eu": 10, "chat": 5, "notation": 10}
    assert fe.full_shares(mix) == fe.full_shares(mix, None) == fe.full_shares(mix, dict(fe.BASE_RATIO))
    s = fe.full_shares(mix, fe.parse_base_ratio("pl=45,en=23,code=20,agent=7,math=5"))
    assert sum(s.values()) == pytest.approx(100)
    assert s["pl"] == pytest.approx(75 * 0.45) and s["en"] == pytest.approx(75 * 0.23)
    assert s["eu"] == 10 and s["chat"] == 5
    assert fe.parse_base_ratio("") is None
    assert fe.parse_base_ratio("pl=50")["en"] == fe.BASE_RATIO["en"]
    with pytest.raises(ValueError):
        fe.parse_base_ratio("xx=1")
    k0, pool = _pool(tmp_path)
    a = fe.run_mix("A", mix, 1.0, k0, pool, tmp_path / "A")
    a2 = fe.run_mix("A2", mix, 1.0, k0, pool, tmp_path / "A2", base_ratio=None)
    b = fe.run_mix("B", mix, 1.0, k0, pool, tmp_path / "B", base_ratio=fe.parse_base_ratio("pl=45,en=23,code=20,agent=7,math=5"))
    for n, f in a["files"].items():
        assert f["sha256"] == a2["files"][n]["sha256"]
    assert "base_ratio" not in a and b["base_ratio"]["pl"] == 45
    assert b["shares_pct"]["pl"] > a["shares_pct"]["pl"] and b["shares_pct"]["code"] < a["shares_pct"]["code"]


def test_grid_needs_uwzglednia_base_ratio():
    grid = {"variants": [{"name": "A", "mix": {"chat": 5}}, {"name": "B", "mix": {"chat": 5}, "base_ratio": {"pl": 60}}]}
    assert fe.grid_needs(grid, 1000.0) == fe.grid_needs({"variants": grid["variants"][:1]}, 1000.0)  # base_ratio nie rusza pul nowych domen


def test_siatka_base_ratio_do_komendy_mix_i_dziedziczone(monkeypatch, tmp_path):
    br = {"pl": 45, "en": 23, "code": 20, "agent": 7, "math": 5}
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [
        {**v, "name": "A", "base_ratio": br}, {**v, "name": "B", "nest_from": "A", "total_vocab": 131072}, {**v, "name": "C"}])
    a, b, c = o.variants
    assert b["base_ratio"] == br and not c.get("base_ratio")
    o.build(a)
    assert "--base-ratio pl=45,en=23,code=20,agent=7,math=5" in next(x for x in cmds if "fetch_eval7" in x)
    cmds.clear()
    o.build(c)
    assert "--base-ratio" not in next(x for x in cmds if "fetch_eval7" in x)


def test_max_udzial_pl_bez_niedoboru():
    sizes = {"train_pl_fineweb2": 183, "train_pl_finepdfs_edu": 100, "train_pl_wikipedia": 67}
    w = fe.OLD_GROUPS["pl"]
    cap = min(sizes[n] / (w[n] / sum(w.values())) for n in sizes)
    assert 349 < cap < 350  # ok. 34,9% miksu 1000 MB bez niedoboru w zadnym pliku


def test_budowa_utwardza_tokenizer_przed_bramkami(monkeypatch, tmp_path):
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [{**v, "name": "A"}])
    (tmp_path / "mix").mkdir()
    (tmp_path / "mix" / "_mix.json").write_text("{}")
    monkeypatch.setattr(type(o), "mix_dir_for", lambda self, v: tmp_path / "mix")
    o.build(o.variants[0])
    mods = [next(w for w in c.split() if w.startswith("tokenizer_lab.")) for c in cmds if "tokenizer_lab." in c]
    assert mods.index("tokenizer_lab.harden") < mods.index("tokenizer_lab.gates")
    h = next(c for c in cmds if "tokenizer_lab.harden" in c).split()
    assert h[-2].endswith("/A/tok") and h[-1].endswith("/A/tok_h")  # wejscie to oryginal, wyjscie kopia obok
    g = next(c for c in cmds if "tokenizer_lab.gates" in c).split()
    assert g[g.index("tokenizer_lab.gates") + 1].endswith("/A/tok_h/tokenizer.json")  # bramki na kopii
    b = next(c for c in cmds if "tokenizer_lab.bgates" in c).split()
    assert b[b.index("tokenizer_lab.bgates") + 1].endswith("/A/tok/tokenizer.json")  # reszta na oryginale
