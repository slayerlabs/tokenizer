"""Testy benchmarku wazonego: reczny przyklad, ziarno, rozbieznosc (a) vs (b), CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import ROOT
from tokenizer_lab import weighted as w

DANE = ROOT / "configs" / "wagi" / "przyklad_wyniki.csv"


def tabela_reczna():
    """X: 2 B/tok w d1 i 8 B/tok w d2; Y: 4 i 4. Surowe sumy, bez dokumentow."""
    wiersze = [
        {"tokenizer": "X", "domena": "d1", "bajty": 200, "tokeny": 100},
        {"tokenizer": "X", "domena": "d2", "bajty": 800, "tokeny": 100},
        {"tokenizer": "Y", "domena": "d1", "bajty": 400, "tokeny": 100},
        {"tokenizer": "Y", "domena": "d2", "bajty": 400, "tokeny": 100},
    ]
    return w.zbuduj_tabele(wiersze)


WAGI = {"nazwa": "t", "status": "zatwierdzone", "wagi": {"d1": 1, "d2": 1}}


def test_agregacja_na_recznym_przykladzie():
    wsp = w.normalizuj({"d1": 1, "d2": 1})
    a, b = w.agreguj({"d1": 2.0, "d2": 8.0}, wsp)
    assert a == pytest.approx(5.0)  # (2 + 8) / 2
    # tokeny na bajt: 0.5 * 0.5 + 0.5 * 0.125 = 0.3125  ->  1 / 0.3125 = 3.2
    assert b == pytest.approx(3.2)


def test_agregacja_wagi_nierowne():
    a, b = w.agreguj({"d1": 2.0, "d2": 8.0}, w.normalizuj({"d1": 3, "d2": 1}))
    assert a == pytest.approx(0.75 * 2 + 0.25 * 8)  # 3.5
    assert b == pytest.approx(1 / (0.75 / 2 + 0.25 / 8))  # 1 / 0.40625


def test_a_i_b_daja_rozne_rankingi():
    wynik = w.analizuj(tabela_reczna(), WAGI, "Y", prob_dirichlet=200, ziarno=1)
    r = wynik["wazone"]
    assert r["X"]["ranga_a"] == 1 and r["Y"]["ranga_a"] == 2  # srednia wazona faworyzuje wartosc odstajaca
    assert r["Y"]["ranga_b"] == 1 and r["X"]["ranga_b"] == 2  # koszt mieszanki: Y taniej
    assert w.rozne_rankingi(wynik)
    assert r["Y"]["rel_a"] == pytest.approx(1.0) and r["Y"]["rel_b"] == pytest.approx(1.0)
    assert r["X"]["rel_b"] == pytest.approx(3.2 / 4.0)
    assert wynik["wzgledne_per_domena"]["X"] == {"d1": pytest.approx(0.5), "d2": pytest.approx(2.0)}


def test_gotowe_bpt_zamiast_surowych_i_brak_bootstrapu():
    wiersze = [
        {"tokenizer": t, "domena": d, "bpt": v}
        for t, d, v in [("X", "d1", 2), ("X", "d2", 8), ("Y", "d1", 4), ("Y", "d2", 4)]
    ]
    wynik = w.analizuj(w.zbuduj_tabele(wiersze), WAGI, "Y", prob_dirichlet=50)
    assert wynik["wazone"]["X"]["a"] == pytest.approx(5.0)
    assert wynik["wazone"]["X"]["b"] == pytest.approx(3.2)
    assert wynik["bootstrap"] is None
    assert any("bootstrap pominiety" in o for o in wynik["ostrzezenia"])


def test_sumowanie_wierszy_bez_dokumentu():
    t = w.zbuduj_tabele(
        [
            {"tokenizer": "X", "domena": "d", "bajty": 100, "tokeny": 50},
            {"tokenizer": "X", "domena": "d", "bajty": 300, "tokeny": 50},
        ]
    )
    assert t["X"]["d"].bpt == pytest.approx(4.0)  # suma bajtow / suma tokenow, nie srednia z 2 i 6


def test_bledne_dane():
    with pytest.raises(ValueError):
        w.zbuduj_tabele([{"tokenizer": "X", "domena": "d", "bajty": 0, "tokeny": 5}])
    with pytest.raises(ValueError, match="baza"):
        w.analizuj(tabela_reczna(), WAGI, "Z")
    brak = {"nazwa": "t", "wagi": {"d1": 1, "d2": 1, "d3": 1}}
    with pytest.raises(ValueError, match="d3"):
        w.analizuj(tabela_reczna(), brak, "Y")


def test_odtwarzalnosc_ziarna():
    tab = w.zbuduj_tabele(w.wczytaj_wiersze(DANE))
    wagi = w.wczytaj_wagi(ROOT / "configs" / "wagi" / "kod-mocny.json")
    r1 = w.analizuj(tab, wagi, "A", prob_dirichlet=500, prob_bootstrap=100, ziarno=7)
    r2 = w.analizuj(tab, wagi, "A", prob_dirichlet=500, prob_bootstrap=100, ziarno=7)
    r3 = w.analizuj(tab, wagi, "A", prob_dirichlet=500, prob_bootstrap=100, ziarno=8)
    assert r1 == r2
    assert r1["dirichlet"] != r3["dirichlet"]


def test_dirichlet_udzialy_sumuja_sie_do_1():
    tab = w.zbuduj_tabele(w.wczytaj_wiersze(DANE))
    wagi = w.wczytaj_wagi(ROOT / "configs" / "wagi" / "rowne.json")
    r = w.analizuj(tab, wagi, "A", prob_dirichlet=300, prob_bootstrap=20)
    for m in ("a", "b"):
        assert sum(r["dirichlet"]["pierwszy"][m].values()) == pytest.approx(1.0)


def test_bootstrap_szum_i_wyrazna_roznica():
    # dwa tokenizery o tym samym B/tok z losowym szumem na dokumentach -> szum
    # trzeci o 20% lepszy -> "lepszy"
    import random

    rng = random.Random(3)
    wiersze = []
    for d in ("d1", "d2"):
        for i in range(60):
            by = rng.randint(800, 1200)
            trudnosc = rng.uniform(0.8, 1.2)
            for t, mnoznik in (("base", 1.0), ("szum", 1.0), ("lepszy", 1.2)):
                szum = rng.gauss(1.0, 0.05) if t == "szum" else 1.0
                tok = max(1, round(by / (4.0 * mnoznik * trudnosc * szum)))
                wiersze.append({"tokenizer": t, "domena": d, "dokument": f"{d}-{i}", "bajty": by, "tokeny": tok})
    wynik = w.analizuj(w.zbuduj_tabele(wiersze), WAGI, "base", prob_dirichlet=50, prob_bootstrap=300, ziarno=1)
    e = wynik["bootstrap"]["tokenizery"]
    assert e["szum"]["b"]["werdykt"].startswith("szum")
    assert e["lepszy"]["b"]["werdykt"] == "lepszy"
    lo, hi = e["lepszy"]["b"]["roznica_proc"]
    assert lo < 20 < hi


def test_cli_markdown_i_json(tmp_path, capsys):
    out = tmp_path / "wynik.json"
    kod = w.main(
        [
            "--wyniki", str(DANE),
            "--wagi", str(ROOT / "configs" / "wagi" / "kod-mocny.json"),
            "--baza", "A",
            "--prob", "200",
            "--bootstrap", "50",
            "--json", str(out),
        ]
    )
    assert kod == 0
    tekst = capsys.readouterr().out
    assert "| tokenizer |" in tekst and "Bootstrap" in tekst and "Dirichlet" in tekst
    dane = json.loads(out.read_text(encoding="utf-8"))
    assert dane["baza"] == "A" and dane["wazone"]["A"]["rel_b"] == pytest.approx(1.0)


def test_cli_blad_zwraca_2(capsys):
    kod = w.main(["--wyniki", str(DANE), "--wagi", str(ROOT / "configs" / "wagi" / "rowne.json"), "--baza", "NIE_MA"])
    assert kod == 2


def test_zestawy_wag_poprawne():
    for plik in sorted((ROOT / "configs" / "wagi").glob("*.json")):
        d = w.wczytaj_wagi(plik)
        assert d.get("opis") and d.get("pochodzenie"), plik.name
        assert sum(d["wagi"].values()) > 0
    assert "TODO" in json.loads((ROOT / "configs" / "wagi" / "mieszanka-treningowa.json").read_text(encoding="utf-8"))


def _dane_dwoch(mnoznik_drugiego: float, szum_drugiego: float):
    import random

    rng = random.Random(11)
    wiersze = []
    for d in ("d1", "d2"):
        for i in range(60):
            by = rng.randint(800, 1200)
            trudnosc = rng.uniform(0.8, 1.2)
            for t, m, sz in (("P", 1.0, 0.0), ("Q", mnoznik_drugiego, szum_drugiego)):
                x = rng.gauss(1.0, sz) if sz else 1.0
                wiersze.append(
                    {"tokenizer": t, "domena": d, "dokument": f"{d}-{i}", "bajty": by, "tokeny": max(1, round(by / (4.0 * m * trudnosc * x)))}
                )
    return w.zbuduj_tabele(wiersze)


def test_lider_vs_drugi_szum_gdy_rowne():
    wynik = w.analizuj(_dane_dwoch(1.0, 0.05), WAGI, "P", prob_dirichlet=20, prob_bootstrap=300, ziarno=2)
    e = wynik["bootstrap"]["lider_vs_drugi"]["b"]
    assert {e["lider"], e["drugi"]} == {"P", "Q"}
    assert e["werdykt"].startswith("szum")
    assert "SZUM" in w.render_markdown(wynik)


def test_lider_vs_drugi_potwierdzony_gdy_wyraznie_lepszy():
    wynik = w.analizuj(_dane_dwoch(1.15, 0.02), WAGI, "P", prob_dirichlet=20, prob_bootstrap=300, ziarno=2)
    e = wynik["bootstrap"]["lider_vs_drugi"]["b"]
    assert e["lider"] == "Q" and e["werdykt"] == "lepszy"
    assert e["roznica_proc"][0] > 0


def _oczekiwany_udzial_grupy(liczba_jezykow_kodu: int, prob: int = 4000) -> float:
    """Srednia waga grupy 'kod' w losowaniach hierarchicznych, dla danej liczby jezykow w grupie."""
    import random

    kod = [f"k{i}" for i in range(liczba_jezykow_kodu)]
    wagi = {**{d: 1.0 for d in kod}, "pl1": 1.0, "en1": 1.0, "ag": 1.0, "ma": 1.0}
    grupy = {"kod": kod, "pl": ["pl1"], "en": ["en1"], "agent": ["ag"], "math": ["ma"]}
    domeny, gi, wew, nazwy, _ = w.uklad_grup(wagi, grupy)
    rng = random.Random(5)
    ik = nazwy.index("kod")
    suma = 0.0
    for _ in range(prob):
        g = w.dirichlet_wagi(rng, [1.0] * len(nazwy))
        suma += sum(g[k] * x for k, x, d in zip(gi, wew, domeny) if k == ik)
    return suma / prob


def test_liczba_jezykow_kodu_nie_zmienia_udzialu_grupy():
    u3, u10 = _oczekiwany_udzial_grupy(3), _oczekiwany_udzial_grupy(10)
    assert u3 == pytest.approx(0.2, abs=0.01)
    assert u10 == pytest.approx(0.2, abs=0.01)


def test_wagi_wewnatrz_grupy_i_bledne_grupy():
    domeny, gi, wew, nazwy, ud = w.uklad_grup({"a": 3, "b": 1, "c": 4}, {"x": ["a", "b"], "y": ["c"]})
    assert wew == [0.75, 0.25, 1.0] and ud == [4, 4]
    with pytest.raises(ValueError, match="bez grupy"):
        w.uklad_grup({"a": 1, "b": 1}, {"x": ["a"]})
    with pytest.raises(ValueError, match="dwoch grupach"):
        w.uklad_grup({"a": 1}, {"x": ["a"], "y": ["a"]})


def test_rowne_i_kod_mocny_udzialy_grup():
    for nazwa, kod in (("rowne", 0.2), ("kod-mocny", 0.4)):
        d = w.wczytaj_wagi(ROOT / "configs" / "wagi" / f"{nazwa}.json")
        suma = sum(d["wagi"].values())
        assert sum(d["wagi"][x] for x in d["grupy"]["kod"]) / suma == pytest.approx(kod)


def test_ostrzezenia_grup_nieznane_zerowe_i_puste():
    assert w.ostrzezenia_grup({"a": 1, "b": 1}, {"x": ["a"], "y": ["b"]}) == []
    o = w.ostrzezenia_grup({"a": 1, "b": 0}, {"x": ["a", "zzz"], "y": ["b"], "z": ["nic"]})
    tekst = "\n".join(o)
    assert "zzz" in tekst and "z waga 0" in tekst
    assert "grupa 'y' nie ma zadnej domeny" in tekst and "grupa 'z' nie ma zadnej domeny" in tekst


def test_publiczne_zestawy_wag_grupy_i_udzialy():
    for nazwa, kod in (("publiczne-rowne", 0.25), ("publiczne-kod-mocny", 40 / 90), ("publiczne-pl-mocny", 0.2), ("ania-vocab-cost", 18 / 90)):
        d = w.wczytaj_wagi(ROOT / "configs" / "wagi" / f"{nazwa}.json")
        assert w.ostrzezenia_grup(d["wagi"], d["grupy"]) == []
        assert sum(d["wagi"][x] for x in d["grupy"]["kod"]) / sum(d["wagi"].values()) == pytest.approx(kod)
        assert "agent" not in d["grupy"]


def test_brak_domeny_z_waga_w_wynikach_to_blad_nie_cichy_pomin():
    with pytest.raises(ValueError, match="nie ma wynikow dla domen"):
        w.sprawdz_zgodnosc(tabela_reczna(), {"d1": 1, "d2": 1, "agent": 1}, "X")
