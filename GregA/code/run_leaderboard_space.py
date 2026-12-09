"""Run the Multilingual Tokenizer Leaderboard's own evaluator on local tokenizer directories, offline, and print
the language-tab columns. Nothing is published: HF_HUB_OFFLINE=1, save_results=False, no upload, no submit.

Space `eduagarcia/multilingual-tokenizer-leaderboard` @ a2366b92, cloned locally;
run with the Space's own venv: <venv>/bin/python -I run_leaderboard_space.py DIR... --space SPACE --bench BENCH --out OUT
Each DIR holds tokenizer.json + tokenizer_config.json (+ special_tokens_map.json), loadable by AutoTokenizer.
"""
import argparse
import json
import os
import sys
from pathlib import Path

COLS = ["ebpb", "fertility", "compression_bytes", "parity_true", "parity_lb", "char_fidelity",
        "freq_cardinality_ratio", "vocab_size", "vocab_near_duplicates", "freq_renyi_efficiency"]
# The live leaderboard divides every model's parity by one shared English token count (checked 2026-12-09):
# `calculate_parity_scores_vectorized` in its `results_aggregator.py` looks the English reference up by domain only.
LB_PARITY_REF = 77241

ap = argparse.ArgumentParser()
ap.add_argument("tokdirs", nargs="+")
ap.add_argument("--space", required=True, help="clone of the Space at a2366b92")
ap.add_argument("--bench", required=True, help="the benchmark at 74fa5907 (download_bench_v6.py)")
ap.add_argument("--langs", nargs="+", default=["pl", "en", "code", "de", "es", "fr", "it"])
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["DATA_DIR"] = str(Path(a.out) / "data")
sys.path.insert(0, a.space)
import tokenizer_evaluate as te  # noqa: E402

bench = Path(a.bench)
hashes = te.precalculate_file_hashes(bench)
meta = te.load_dataset_meta(bench / "dataset_meta.yaml")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
table = {}
for d in a.tokdirs:
    name = Path(d).name
    df = te.run_benchmark(model_name=d, benchmark_dir=bench, langs=a.langs, verbose=False, save_results=False,
                          force_rerun=True, benchmark_file_hashes=hashes, tokenizer_hash_cache=None)
    df.to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    par = df[df["evaluation_type"] == "parity"]
    en_ref = par[par["reference"]]["total_tokens"].sum()
    for r in te.calculate_overall_for_model(df, meta=meta)["lang_overalls"]:
        row = {c: r.get(c) for c in COLS}
        own = par[(par["lang"] == r["lang"]) & (~par["reference"])]["total_tokens"].sum()
        row["parity_true"] = round(own / en_ref, 3) if own and en_ref else None
        row["parity_lb"] = round(own / LB_PARITY_REF, 3) if own else None
        table[f"{name}|{r['lang']}"] = row
json.dump(table, open(out / "summary.json", "w"), indent=1)
for lang in a.langs:
    print(f"== {lang}")
    print("tokenizer", *COLS, sep="\t")
    for d in a.tokdirs:
        row = table.get(f"{Path(d).name}|{lang}", {})
        print(Path(d).name, *[row.get(c) for c in COLS], sep="\t")
