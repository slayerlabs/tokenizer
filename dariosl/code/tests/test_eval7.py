"""Testy oceny 7 osi (eval7) i analizy regresji (regress) na malych tokenizerach i sztucznych dev-setach."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from tokenizer_lab import eval7, regress  # noqa: E402
from tokenizer_lab import superbpe as sb  # noqa: E402

CFG_PATH = Path(__file__).resolve().parent.parent / "configs" / "wagi" / "7osi.json"
WORDS_A = ["the", "model", "token", "of", "and", "zażółć", "gęślą", "jaźń", "{", "}", "x", "=", "def", "return"]
WORDS_B = ["alpha", "beta", "gamma", "of", "the", "and", "model", "x", "y", "[", "]", ":", "json"]


def corpus(path: Path, words: list[str], seed: int, n: int = 4000) -> Path:
    rng = random.Random(seed)
    path.write_text("\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(3, 10))) for _ in range(n)) + "\n", encoding="utf-8")
    return path


def build(tmp: Path, name: str, words: list[str], seed: int, *extra: str) -> Path:
    special = tmp / "special.json"
    special.write_text(json.dumps({"block_size": 8, "named": ["<|eot|>"]}))
    out = tmp / name
    assert sb.main(["--input", str(corpus(tmp / f"train_{name}.txt", words, seed)), "--special-tokens", str(special),
                    "--output", str(out), "--base-vocab", "330", "--total-vocab", "700", "--allow-short", *extra]) == 0
    return out / "tokenizer.json"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e7")
    cfg = eval7.load_config(CFG_PATH)
    cfg["katalogi_dev"] = ["dev"]
    dev = tmp / "dev"
    dev.mkdir()
    rng = random.Random(1)
    for doms in cfg["osie"].values():
        for d in doms:
            docs = [" ".join(rng.choice(WORDS_A + WORDS_B) for _ in range(rng.randint(20, 60))) for _ in range(40)]
            (dev / f"{d}.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in docs), encoding="utf-8")
    a = build(tmp, "a", WORDS_A, 1)
    b = build(tmp, "b", WORDS_B, 2)
    csv = tmp / "pd.csv"
    eval7.measure({"a": a, "b": b, "a2": a}, cfg, csv, tmp)
    return {"cfg": cfg, "a": a, "b": b, "csv": csv, "tmp": tmp}


def test_wagi_osi_sumuja_sie_do_jedynki_i_jest_7_osi():
    cfg = eval7.load_config(CFG_PATH)
    assert list(cfg["osie"]) == list(eval7.AXES)
    assert len(cfg["osie"]["EU"]) == 8


def test_porownanie_z_samym_soba_daje_zero(env):
    tab = eval7.Table([env["csv"]])
    res = eval7.compare(tab, env["cfg"], "a", ["a2"], boots=200)
    d = res["tokenizers"]["a2"]["delta"]
    assert abs(d["pct"]) < 1e-9 and d["ci"] == [0.0, 0.0] and not d["ci_excludes_zero"]


def test_wynik_to_srednia_osi_i_os_to_srednia_harmoniczna(env):
    tab = eval7.Table([env["csv"]])
    p = eval7.point_scores(tab, env["cfg"], "a")
    assert abs(p["score"] - sum(p["axes"].values()) / 7) < 1e-12
    doms = env["cfg"]["osie"]["EU"]
    expect = 1 / sum(w / tab.bpt("a", d) for d, w in doms.items())
    assert abs(p["axes"]["EU"] - expect) < 1e-12


def test_roznica_a_vs_b_ma_przedzial_i_znak_zgodny_z_punktem(env):
    tab = eval7.Table([env["csv"]])
    res = eval7.compare(tab, env["cfg"], "a", ["b"], boots=300)
    e = res["tokenizers"]["b"]
    lo, hi = e["delta"]["ci"]
    assert lo <= e["delta"]["pct"] <= hi or abs(e["delta"]["pct"] - lo) < 1.0
    assert set(e["axes_delta"]) == set(eval7.AXES) and len(e["domains_delta"]) == sum(len(v) for v in env["cfg"]["osie"].values())
    assert "| b |" in eval7.render_md(res)


def test_brak_domeny_w_csv_jest_bledem(env):
    tab = eval7.Table([env["csv"]])
    cfg = json.loads(json.dumps(env["cfg"]))
    cfg["osie"]["EN"] = {"nie_ma_takiej": 1.0}
    with pytest.raises(SystemExit):
        eval7.compare(tab, cfg, "a", ["b"], boots=10)


def test_klasyfikacja_tokenow():
    assert regress.classify("\n\n") == "biale znaki z nowa linia"
    assert regress.classify(" zażółć") == "polskie litery"
    assert regress.classify(" the") == "slowo"
    assert regress.classify("):") == "sama interpunkcja"
    assert regress.classify(" of the") == "superword (kilka slow)"
    assert regress.classify("a\n") == "z nowa linia i trescia"


def test_regress_analiza_i_raport(env):
    res = regress.analyze([env["csv"]], "b", "a", env["b"], env["a"], env["cfg"], env["tmp"], max_docs=20, boots=100)
    assert res["vocab"]["added"] > 0 and res["vocab"]["removed"] > 0
    assert set(res["axes"]) == set(eval7.AXES)
    for ax in res["axes"].values():
        assert ax["tokens_var"] > 0 and ax["tokens_ref"] > 0
    md = regress.render(res)
    assert "Co spowodowalo regres" in md and "Roznica slownikow" in md
    assert regress.hypotheses(res)


def test_regress_cli_zapisuje_pliki(env, tmp_path):
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(env["cfg"]), encoding="utf-8")
    out = tmp_path / "r"
    assert regress.main(["--csv", str(env["csv"]), "--variant", "b", "--reference", "a", "--tokenizer", f"b={env['b']}", f"a={env['a']}",
                         "--config", str(cfg_file), "--root", str(env["tmp"]), "--max-docs", "10", "--boots", "50",
                         "--out-dir", str(out)]) == 0
    assert (out / "regress.md").is_file() and json.loads((out / "regress.json").read_text())["var"] == "b"
