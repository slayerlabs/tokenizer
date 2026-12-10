"""End-to-end: dwa male tokenizery -> evaluate --per-doc-csv -> weighted (ranking + bootstrap)."""

from __future__ import annotations

import csv
import json

from tokenizers import Tokenizer

from tokenizer_lab import evaluate, train
from tokenizer_lab import weighted as w


def _trenuj(tmp_path, corpus_file, nazwa, vocab):
    out = tmp_path / nazwa
    assert train.main(["--input", str(corpus_file), "--vocab-size", str(vocab),
                       "--pretokenizer", "llama3", "--reserved", "4", "--output", str(out)]) == 0
    return out / "tokenizer.json"


def test_per_doc_csv_do_weighted(tmp_path, corpus_file):
    maly = _trenuj(tmp_path, corpus_file, "maly", 300)
    duzy = _trenuj(tmp_path, corpus_file, "duzy", 500)
    pl = ["zażółć gęślą jaźń", "szkoła dziecko mówić", "świat żółw mąka łódź", "gęślą świat szkoła"]
    en = ["the model token language", "small vocabulary cost", "learning the model", "token cost the"]
    (tmp_path / "pl.jsonl").write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in pl) + "\n", encoding="utf-8")
    (tmp_path / "en.txt").write_text("\n".join(en) + "\n\n", encoding="utf-8")  # pusta linia pomijana
    wyj = tmp_path / "per_doc.csv"

    rc = evaluate.main(["--tokenizer", f"maly={maly}", f"duzy={duzy}",
                        "--test", f"pl={tmp_path / 'pl.jsonl'}", f"en={tmp_path / 'en.txt'}",
                        "--per-doc-csv", str(wyj)])
    assert rc == 0

    wiersze = list(csv.DictReader(wyj.open(encoding="utf-8")))
    assert list(wiersze[0]) == ["tokenizer", "domena", "dokument", "bajty", "tokeny"]
    assert len(wiersze) == 2 * 8
    tok = Tokenizer.from_file(str(maly))
    pierwszy = next(r for r in wiersze if r["tokenizer"] == "maly" and r["domena"] == "pl" and r["dokument"] == "1")
    assert int(pierwszy["bajty"]) == len(pl[0].encode("utf-8"))
    assert int(pierwszy["tokeny"]) == len(tok.encode(pl[0], add_special_tokens=False).ids)

    wagi = tmp_path / "wagi.json"
    wagi.write_text(json.dumps({"nazwa": "t", "status": "zatwierdzone", "wagi": {"pl": 1, "en": 1}}), encoding="utf-8")
    tabela = w.zbuduj_tabele(w.wczytaj_wiersze(wyj))
    wynik = w.analizuj(tabela, w.wczytaj_wagi(wagi), "maly", prob_dirichlet=50, prob_bootstrap=20)
    assert set(wynik["wazone"]) == {"maly", "duzy"}
    # wiekszy slownik nie moze kompresowac gorzej niz mniejszy na tych samych danych
    assert wynik["wazone"]["duzy"]["a"] >= wynik["wazone"]["maly"]["a"] * 0.95
    assert wynik["bootstrap"] and not any("bootstrap pominiety" in o for o in wynik["ostrzezenia"])

    out_json = tmp_path / "w.json"
    assert w.main(["--wyniki", str(wyj), "--wagi", str(wagi), "--baza", "maly",
                   "--prob", "50", "--bootstrap", "20", "--json", str(out_json)]) == 0


def test_measure_file_nie_liczy_tokenow_specjalnych_z_post_processora(tmp_path, corpus_file):
    """BOS dodawany przez post_processor (Gemma, Bielik, Llama) nie moze zawyzac liczby tokenow."""
    from tokenizers.processors import TemplateProcessing

    sciezka = _trenuj(tmp_path, corpus_file, "bos", 300)
    tok = Tokenizer.from_file(str(sciezka))
    bos_id = tok.token_to_id("<|endoftext|>") if tok.token_to_id("<|endoftext|>") is not None else 0
    bos = tok.id_to_token(bos_id)
    tok.post_processor = TemplateProcessing(single=f"{bos} $A", special_tokens=[(bos, bos_id)])
    teksty = ["zażółć gęślą jaźń", "the model token"]
    bez = sum(len(e.ids) for e in tok.encode_batch(teksty, add_special_tokens=False))
    z = sum(len(e.ids) for e in tok.encode_batch(teksty))
    assert z == bez + len(teksty)  # post_processor naprawde dodaje BOS
    wynik, _ = evaluate.measure_file(tok, teksty)
    assert wynik["tokens_nfc"] == bez
    assert wynik["reversible_all"]
