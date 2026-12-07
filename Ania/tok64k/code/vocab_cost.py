"""What does a bigger vocabulary cost and buy, per model size? (a calculation, not a measurement)

Forward FLOPs per token ~ 2*N_core + 2*d*V (the output projection; the input embedding is a lookup).
Cost per byte = FLOPs per token / bytes per token, with bytes/token measured by bench.py.
Model shapes: 4.2B from the SlayerEdge Mid-28L deck (d=3072); 11B and 100B are assumed shapes (d=4096, d=10240).

usage: python vocab_cost.py ours:nest256_64k ours:nest256_96k ours:nest256_128k ...
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"4.2B (d=3072)": (4.0e9, 3072), "11B (d=4096, assumed)": (10.7e9, 4096), "100B (d=10240, assumed)": (98.7e9, 10240)}
DOMAINS = {"PL": 0.35, "EN": 0.30, "CODE": 0.18, "AGENT": 0.10, "MATH": 0.07}  # weights = assumed pretraining mix


def main(names):
    r = json.loads((ROOT / "results" / "bench.json").read_text())["tokenizers"]
    rows = []
    for n in names:
        t = r[n]
        agg = {k.upper(): v for k, v in t["aggregate"].items()}
        bpt = 1 / sum(w / agg[d] for d, w in DOMAINS.items())  # mix-weighted bytes/token (harmonic: tokens add up)
        rows.append((n, t["vocab_size"], agg, bpt))
    base = rows[0]
    print("| tokenizer | vocab | " + " | ".join(DOMAINS) + " | mix B/tok | tokens vs first | "
          + " | ".join(f"cost/byte {m}" for m in MODELS) + " | emb params 4.2B |")
    print("|---|---:|" + "---:|" * (len(DOMAINS) + 2 + len(MODELS) + 1))
    for n, V, agg, bpt in rows:
        cells = [f"{agg[d]:.3f}" for d in DOMAINS]
        costs = []
        for core, d in MODELS.values():
            per_byte = (2 * core + 2 * d * V) / bpt
            per_byte0 = (2 * core + 2 * d * base[1]) / base[3]
            costs.append(f"{100 * (per_byte / per_byte0 - 1):+.1f}%")
        print(f"| {n} | {V} | " + " | ".join(cells) + f" | {bpt:.3f} | {100 * (base[3] / bpt - 1):+.1f}% | "
              + " | ".join(costs) + f" | {V * 3072 / 1e6:.0f}M |")


if __name__ == "__main__":
    main(sys.argv[1:])
