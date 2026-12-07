"""pOnczek-v2-64k: 7-axis SOTA 65,536-vocab tokenizer.

Adds missing MAT/NOT (FineMath-4+ / LaTeX) and EU (DE/FR/ES) to pOnczek-v1's winning
cross-digit SuperBPE architecture so we keep #1 on PRIMARY (PL/EN/KOD) while
massively boosting MAT, NOT, and EU (7-axis score).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from eval_harness import build_independent_eval_suite
from run_x2 import CORPUS, OUT, train_x2

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
PUB_BENCH = ROOT / "public_bench"


def fetch_math_and_eu():
    # 1. FineMath-4+ (MAT + LaTeX NOT) — train (60 MB) + OOD eval (1.5 MB from later rows)
    math_tr = CORPUS / "math.jsonl"
    math_ev = PUB_BENCH / "math_ood.txt"
    if not (math_tr.exists() and math_ev.exists()):
        print("  [fetch] HuggingFaceTB/finemath :: finemath-4plus/train-00000-of-00064.parquet (60 MB)", flush=True)
        p = hf_hub_download(repo_id="HuggingFaceTB/finemath", filename="finemath-4plus/train-00000-of-00064.parquet", repo_type="dataset")
        pf = pq.ParquetFile(p)
        tr_b, ev_b = 0, 0
        with math_tr.open("w", encoding="utf-8") as ft, math_ev.open("w", encoding="utf-8") as fe:
            for b in pf.iter_batches(batch_size=512, columns=["text"]):
                for v in b.column(0).to_pylist():
                    if not v or len(v) < 60:
                        continue
                    nb = len(v.encode("utf-8"))
                    if ev_b < 1_500_000:
                        fe.write(v + "\n\n")
                        ev_b += nb
                    elif tr_b < 60_000_000:
                        ft.write(json.dumps(v, ensure_ascii=False) + "\n")
                        tr_b += nb
                    else:
                        break
                if tr_b >= 60_000_000:
                    break
    else:
        print("  [cached] math.jsonl & math_ood.txt")

    # 2. EU languages (DE + FR + ES from FineWeb-2, 20 MB each train + 0.5 MB each OOD eval)
    eu_tr = CORPUS / "eu.jsonl"
    eu_ev = PUB_BENCH / "eu_ood.txt"
    if not (eu_tr.exists() and eu_ev.exists()):
        with eu_tr.open("w", encoding="utf-8") as ft, eu_ev.open("w", encoding="utf-8") as fe:
            for lang in ["deu_Latn", "fra_Latn", "spa_Latn"]:
                print(f"  [fetch] HuggingFaceFW/fineweb-2 :: data/{lang}/train/000_00000.parquet (20 MB)", flush=True)
                p = hf_hub_download(repo_id="HuggingFaceFW/fineweb-2", filename=f"data/{lang}/train/000_00000.parquet", repo_type="dataset")
                pf = pq.ParquetFile(p)
                tr_b, ev_b = 0, 0
                for b in pf.iter_batches(batch_size=512, columns=["text"]):
                    for v in b.column(0).to_pylist():
                        if not v or len(v) < 60:
                            continue
                        nb = len(v.encode("utf-8"))
                        if ev_b < 500_000:
                            fe.write(v + "\n\n")
                            ev_b += nb
                        elif tr_b < 20_000_000:
                            ft.write(json.dumps(v, ensure_ascii=False) + "\n")
                            tr_b += nb
                        else:
                            break
                    if tr_b >= 20_000_000:
                        break
    else:
        print("  [cached] eu.jsonl & eu_ood.txt")


def eval_7axes(cands: list[tuple[str, Path]]):
    ref_dir = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_next\out")
    all_toks = [
        ("ania_tok64k", ref_dir / "ania_tok64k.json"),
        ("arek_v8", ref_dir / "arek_v8_64k.json"),
        ("pOnczek-v1-64k", OUT / "x2_crossdig_sw22k.json"),
    ] + cands

    local = build_independent_eval_suite()
    slices = {
        "PL": (PUB_BENCH / "fw2_pl_ood.txt").read_text(encoding="utf-8"),
        "EN": (PUB_BENCH / "fwe_en_ood.txt").read_text(encoding="utf-8"),
        "KOD": local["Code_Py"],
        "EU": (PUB_BENCH / "eu_ood.txt").read_text(encoding="utf-8"),
        "MAT": (PUB_BENCH / "math_ood.txt").read_text(encoding="utf-8"),
        "CHAT": local["Agent_Real"],
        "STRUCT": local["Struct_OOD"],
    }

    print("\n=== 7-AXIS OOD LEADERBOARD (BPT = Bytes/Token, higher = better) ===")
    hdr = f"{'Tokenizer':<20} | {'PL':>6} {'EN':>6} {'KOD':>6} | {'PRIMARY':>7} | {'EU':>6} {'MAT':>6} {'CHAT':>6} {'STRUCT':>6} | {'SCORE7':>7}"
    print(hdr)
    print("-" * len(hdr))
    res = {}
    for name, path in all_toks:
        tk = Tokenizer.from_file(str(path))
        tk.encode_special_tokens = True
        sc = {k: len(txt.encode("utf-8")) / max(1, len(tk.encode(txt, add_special_tokens=False).ids)) for k, txt in slices.items()}
        prim = (sc["PL"] + sc["EN"] + sc["KOD"]) / 3
        s7 = sum(sc.values()) / len(sc)
        res[name] = {"bpt": sc, "primary": prim, "score7": s7}
        print(f"{name:<20} | {sc['PL']:>6.3f} {sc['EN']:>6.3f} {sc['KOD']:>6.3f} | {prim:>7.3f} | {sc['EU']:>6.3f} {sc['MAT']:>6.3f} {sc['CHAT']:>6.3f} {sc['STRUCT']:>6.3f} | {s7:>7.3f}")
    (OUT / "ponczek_v2_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    mix_v2 = {
        "pl": 0.21,
        "pl_wiki": 0.06,
        "en": 0.22,
        "code": 0.28,
        "agent": 0.06,
        "agent_nemo": 0.05,
        "math": 0.06,
        "eu": 0.04,
        "struct": 0.02,
    }
    cands = [
        ("pOnczek-v2-sw22k", train_x2("ponczek_v2_sw22k", mix_v2, budget_mb=1100.0, n_super=22528, digits="d3", cross_digits=True, maxlen=48, max_sym=8)),
        ("pOnczek-v2-sw26k", train_x2("ponczek_v2_sw26k", mix_v2, budget_mb=1100.0, n_super=26624, digits="d3", cross_digits=True, maxlen=48, max_sym=8)),
    ]
    eval_7axes(cands)
