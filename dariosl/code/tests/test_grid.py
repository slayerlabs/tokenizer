"""Testy siatki wariantow i orkiestratora (bez budowania): poprawnosc plikow siatki, rozwiazywanie wariantow, limity RAM."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tokenizer_lab import fetch_eval7 as fe

ROOT = Path(__file__).resolve().parent.parent
GRIDS = sorted((ROOT / "remote").glob("grid_*.json"))


def load_orch(monkeypatch, tmp_path, grid: Path, dry: bool = False):
    monkeypatch.setenv("GRID", str(grid))
    monkeypatch.setenv("RESULTS", str(tmp_path / "res"))
    monkeypatch.setenv("DRY", "1" if dry else "0")
    spec = importlib.util.spec_from_file_location("orch_under_test", ROOT / "remote" / "orchestrate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orch_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod.Orchestrator()


@pytest.mark.parametrize("grid", GRIDS, ids=lambda p: p.name)
def test_siatka_jest_poprawna(grid):
    g = json.loads(grid.read_text(encoding="utf-8"))
    names = [v["name"] for v in g["variants"]]
    assert len(names) == len(set(names))
    for v in g["variants"]:
        if "mix" in v:
            assert set(v["mix"]) <= {"eu", "chat", "notation"}
        fe.full_shares({**g.get("base_mix", {}), **v.get("mix", {})})  # nie przekracza 100%
        if v.get("nest_from"):
            assert v["nest_from"] in names or v["nest_from"].startswith("V")
        base = v.get("base_vocab", g["defaults"]["base_vocab"])
        assert base % 256 == 0 and base < v.get("total_vocab", g["defaults"]["total_vocab"])
    for ref in g["compare_to"]:
        assert ref == g["reference"]["name"] or ref in names
    assert fe.grid_needs(g, 1000)  # pule do pobrania


def test_runda1_zawiera_wymagane_warianty():
    g = json.loads((ROOT / "remote" / "grid_r1.json").read_text(encoding="utf-8"))
    by = {v["name"]: v for v in g["variants"]}
    notation = {n: by[n].get("mix", {}).get("notation", g["base_mix"]["notation"]) for n in ("N0", "N5", "N15", "N20")}
    assert notation == {"N0": 0, "N5": 5, "N15": 15, "N20": 20}
    assert {by["E5"]["mix"]["eu"], by["E15"]["mix"]["eu"]} == {5, 15}
    assert {by["C0"]["mix"]["chat"], by["C10"]["mix"]["chat"]} == {0, 10}
    assert by["K0"]["data"] == "v01" and by["P8"]["max_super_parts"] == 8
    d = g["defaults"]["total_vocab"] - 256
    frac = lambda base: (g["defaults"]["total_vocab"] - 256 - base) / d  # noqa: E731
    assert round(frac(g["defaults"]["base_vocab"]), 2) == 0.25
    assert round(frac(by["S12"]["base_vocab"]), 2) == 0.12 and by["S0"]["scope"] == "none"
    assert not any(v.get("nest_from") for v in g["variants"])  # 128k w osobnej rundzie


def test_orkiestrator_rozwiazuje_warianty_i_limit_ram(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r1.json")
    assert len(o.variants) == 13 and o.variants[0]["name"] == "V1"
    n20 = next(v for v in o.variants if v["name"] == "N20")
    assert n20["mix"] == {"eu": 10, "chat": 5, "notation": 20}
    assert o.max_par >= 1
    # sizing: 256 GB RAM i 64 rdzenie, 28 GB na budowe -> 7 budow naraz
    assert int(max(1, (256 * 0.92 - 16) // 28)) == 7


def test_suchy_przebieg_skaluje_slowniki(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r1.json", dry=True)
    v1 = next(v for v in o.variants if v["name"] == "V1")
    assert v1["total_vocab"] == 12288 and v1["base_vocab"] == 9216
    assert o.mb == 20


def test_zagniezdzony_dziedziczy_mieszanke_rodzica(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r2_przyklad.json")
    child = next(v for v in o.variants if v["name"] == "V1_128k")
    parent = next(v for v in o.variants if v["name"] == "V1")
    assert child["mix"] == parent["mix"] and child["total_vocab"] == 131072


# ---------------------------------------------------------------- runda 5: rozszerzona pula PL (pl_pool)

PLX_AVAIL_OLD = {"train_pl_fineweb2": 183_400_000, "train_pl_finepdfs_edu": 100_000_000, "train_pl_wikipedia": 66_700_000}


def _avail_ext() -> dict:
    """Rozmiary: stare pliki K0 + deklarowane rozmiary nowych pul PL; reszta nieograniczona."""
    av = {c.pool_name: 10**12 for c in fe.components()}
    av.update({n: 10**12 for g in fe.OLD_GROUPS.values() for n in g})
    av.update(PLX_AVAIL_OLD)
    av.update({c.pool_name: int(c.pool_mb * 1e6) for c in fe.pl_extra_components()})
    return av


def test_pl_pool_ext_pozwala_na_50_proc_pl_bez_niedoboru():
    av = _avail_ext()
    shares = fe.full_shares({"eu": 5, "chat": 10, "notation": 10}, {"pl": 50, "en": 10.7692, "code": 9.6154, "agent": 2.6923, "math": 1.9231})
    ext = fe.plan_mix(shares, 1000.0, av, "ext")
    assert ext["_group_shortfall"].get("pl", 0) == 0 and all(p["shortfall"] == 0 for k, p in ext.items() if k != "_group_shortfall")
    assert abs(sum(p["quota"] for k, p in ext.items() if k != "_group_shortfall" and p["group"] == "pl") - 500e6) < 1e5
    base = fe.plan_mix(shares, 1000.0, av)  # bez ext PL tej wielkosci nie da sie zlozyc
    assert base["_group_shortfall"]["pl"] > 100e6


def test_pl_pool_base_domyslny_plan_bit_w_bit_i_nowe_pule_niewidoczne():
    shares = fe.full_shares({"eu": 15, "chat": 10, "notation": 10})
    assert fe.plan_mix(shares, 1000.0, None) == fe.plan_mix(shares, 1000.0, None, "base")
    assert not any(n.startswith("train_pl_") and n.endswith("_x1") for n in fe.plan_mix(shares, 1000.0, None))
    assert set(fe.group_members("pl", "ext")) == set(fe.OLD_GROUPS["pl"]) | {c.pool_name for c in fe.pl_extra_components()}
    with pytest.raises(ValueError):
        fe.group_members("pl", "zle")


def test_nowe_pule_pl_w_nazwach_pl_i_rozlaczne_z_dev():
    import re
    from tokenizer_lab.superbpe import DEFAULT_PL_PATTERN
    assert fe.pl_extra_overlaps() == []
    for c in fe.pl_extra_components():
        assert re.search(DEFAULT_PL_PATTERN, c.pool_name + ".txt") and c.license and c.pool_mb > 0 and c.revision
        assert c.pool_name not in {x.pool_name for x in fe.components()}
    wiki = next(c for c in fe.pl_extra_components() if c.kind == "dynawiki")
    assert set(fe.K0_WIKI_GROUPS) <= set(wiki.train["skip_groups"])


def test_grid_r5_udzialy_pl_i_potrzeby_pul():
    g = json.loads((ROOT / "remote" / "grid_r5.json").read_text(encoding="utf-8"))
    by = {v["name"]: v for v in g["variants"]}
    assert len(by) == 16 and g["compare_to"] == ["v01", "L_nl"]
    assert g["defaults"]["max_super_parts"] == 8 and g["defaults"]["total_vocab"] == 65536 and g["defaults"]["base_vocab"] == 49152
    want = {"P35": 35, "P42": 42, "P50": 50, "P42_E10": 42, "P42_nfd0": 42, "P42_nfd10": 42, "P42_N5": 42}
    for n, pl in want.items():
        v = by[n]
        mix = {**g["base_mix"], **v["mix"]}
        s = fe.full_shares(mix, v["base_ratio"])
        assert abs(s["pl"] - pl) < 0.01 and v["pl_pool"] == "ext", n
        assert abs(s["en"] / s["code"] - 28 / 25) < 1e-3 and abs(s["agent"] / s["math"] - 7 / 5) < 1e-3
        assert by[n + "_128k"]["nest_from"] == n and by[n + "_128k"]["total_vocab"] == 131072
    assert by["P42_nfd0"]["nfd_frac"] == 0.0 and by["P42_nfd10"]["nfd_frac"] == 0.1 and by["P42_N5"]["mix"]["notation"] == 5
    assert "pl_pool" not in by["L_nl"] and by["L_nl"]["mix"] == {"eu": 15, "chat": 10, "notation": 10}
    need = fe.grid_needs(g, 1000)
    for c in fe.pl_extra_components():
        assert need[c.pool_name] >= c.pool_mb * 1e6
    # wszystkie warianty planowalne bez niedoboru przy deklarowanych rozmiarach pul
    av = _avail_ext()
    for n in want:
        v = by[n]
        p = fe.plan_mix(fe.full_shares({**g["base_mix"], **v["mix"]}, v["base_ratio"]), 1000.0, av, "ext")
        assert not p["_group_shortfall"].get("pl") and not any(x["shortfall"] for k, x in p.items() if k != "_group_shortfall"), n


def test_orkiestrator_dziedziczy_pl_pool_i_przekazuje_do_mix(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r5.json")
    child = next(v for v in o.variants if v["name"] == "P50_128k")
    parent = next(v for v in o.variants if v["name"] == "P50")
    assert child["pl_pool"] == "ext" and child["base_ratio"] == parent["base_ratio"] and child["mix"] == parent["mix"]
    assert not next(v for v in o.variants if v["name"] == "L_nl").get("pl_pool")
    assert next(v for v in o.variants if v["name"] == "P42_nfd0_128k")["nfd_frac"] == 0.0


def test_mix_ext_czerpie_z_nowych_pul_i_zapisuje_pl_pool(tmp_path):
    k0, pool = tmp_path / "k0", tmp_path / "pool"
    k0.mkdir(); pool.mkdir()
    for g in fe.OLD_GROUPS.values():
        for n in g:
            (k0 / f"{n}.txt").write_text("".join(f"{n} linia {i}\n" for i in range(4000)))
    for c in fe.pool_components():
        (pool / f"{c.pool_name}.txt").write_text("".join(f"{c.name} wiersz {i}\n" for i in range(4000)))
    a = fe.run_mix("A", {"eu": 10}, 0.2, k0, pool, tmp_path / "A")
    b = fe.run_mix("B", {"eu": 10}, 0.2, k0, pool, tmp_path / "B", pl_pool="ext")
    assert "pl_pool" not in a and b["pl_pool"] == "ext"
    assert not any(n.endswith("_x1") for n in a["files"]) and any(n.endswith("_x1") for n in b["files"])
