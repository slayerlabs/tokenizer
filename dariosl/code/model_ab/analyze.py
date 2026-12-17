"""Analiza wynikow E-005: rownosc bajtow, BPB per domena (srednia i rozrzut po ziarnach), kontrasty zarejestrowane.

Uklad wejscia: <results>/<tokenizer>/s<ziarno>/{results.json,per_doc.jsonl}.
Kontrasty (rejestrowane PRZED danymi): trzy glowne (CONTRASTS) + informacyjne. Reguła: roznica jest
"rzeczywista" tylko gdy (i) przedzial 95% z sparowanego bootstrapu po dokumentach (te same losowania dla
obu modeli, wszystkie ziarna razem) nie obejmuje 0 ORAZ (ii) roznica ma ten sam znak w KAZDYM ziarnie.
Inaczej "szum". Przy 3 ziarnach rozrzut miedzy ziarnami to tylko przyblizenie.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PROFILE = {"pl": 25.0, "en": 25.0, "code": 25.0, "math": 25.0}
PRACTICAL_PCT = 0.5  # prog istotnosci praktycznej: % wazonego BPB (propozycja do zamrozenia)
CONTRASTS_PRIMARY = [("ours-def64", "ania-tok64k"), ("ours-def64", "slayer-v8"), ("ours-def64", "ours-nosuper64")]
CONTRASTS_INFO = [("ania-tok64k", "slayer-v8"), ("ours-def128", "ours-def64")]


def load(results: Path) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for rj in sorted(results.glob("*/s*/results.json")):
        r = json.loads(rj.read_text())
        docs: dict[tuple[str, str], tuple[float, int]] = {}
        for line in (rj.parent / "per_doc.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            d = json.loads(line)
            docs[(d["domain"], d["id"])] = (d["bits"], d["bytes"])
        r["_docs"] = docs
        cb = rj.parent / "eval_bytes_ctx.json"
        r["_ctxbytes"] = json.loads(cb.read_text()) if cb.exists() else None
        out.setdefault(rj.parent.parent.name, {})[r["seed"]] = r
    return out


def check_equal_bytes(runs: dict[str, dict[int, dict]]) -> list[str]:
    """Dla kazdego ziarna: identyczna lista (shard, bajty) i identyczne bajty evalu u wszystkich tokenizerow."""
    problems = []
    seeds = sorted({s for t in runs.values() for s in t})
    for s in seeds:
        shas = {t: r[s]["bytes_consumed_sha256"] for t, r in runs.items() if s in r}
        if len(set(shas.values())) > 1:
            problems.append(f"ziarno {s}: rozne listy zuzytych shardow/bajtow: {shas}")
        eb = {t: sum(v["bytes"] for v in r[s]["eval_per_domain"].values()) for t, r in runs.items() if s in r}
        if len(set(eb.values())) > 1:
            problems.append(f"ziarno {s}: rozne bajty evalu: {eb}")
    return problems


def weighted(per_domain_bpb: dict[str, float]) -> float:
    tot = sum(PROFILE.values())
    return sum(per_domain_bpb[d] * w for d, w in PROFILE.items()) / tot


def contrast(runs, a: str, b: str, n_boot: int = 2000, seed: int = 20261207) -> dict:
    seeds = sorted(set(runs[a]) & set(runs[b]))
    if not seeds:
        return {"a": a, "b": b, "error": "brak wspolnych ziaren"}
    rng = np.random.default_rng(seed)
    per_seed = {}
    # tablice per domena: (ziarno, dokument) -> bity a, bity b, bajty
    dom_arrays = {}
    for dom in PROFILE:
        keys = sorted(k for k in runs[a][seeds[0]]["_docs"] if k[0] == dom)
        by = np.array([runs[a][seeds[0]]["_docs"][k][1] for k in keys], dtype=float)
        A = np.array([[runs[a][s]["_docs"][k][0] for k in keys] for s in seeds])
        Bm = np.array([[runs[b][s]["_docs"][k][0] for k in keys] for s in seeds])
        dom_arrays[dom] = (A, Bm, by)
    for si, s in enumerate(seeds):
        diffs = {d: dom_arrays[d][0][si].sum() / dom_arrays[d][2].sum() - dom_arrays[d][1][si].sum() / dom_arrays[d][2].sum()
                 for d in PROFILE}
        per_seed[s] = {"weighted": weighted(diffs), "domains": diffs}
    point = float(np.mean([v["weighted"] for v in per_seed.values()]))
    boots = np.empty(n_boot)
    dom_boots = {d: np.empty(n_boot) for d in PROFILE}
    for k in range(n_boot):
        dd = {}
        for dom, (A, Bm, by) in dom_arrays.items():
            idx = rng.integers(0, len(by), len(by))
            dd[dom] = float(np.mean((A[:, idx].sum(1) - Bm[:, idx].sum(1)) / by[idx].sum()))
        boots[k] = weighted(dd)
        for dom in PROFILE:
            dom_boots[dom][k] = dd[dom]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = {int(np.sign(v["weighted"])) for v in per_seed.values()}
    real = (lo > 0 or hi < 0) and len(signs) == 1 and 0 not in signs
    ref = float(np.mean([runs[b][s]["weighted_bpb_publiczne_rowne"] for s in seeds]))  # skala: wazone BPB tokenizera b
    rel, rlo, rhi = (100 * point / ref, 100 * float(lo) / ref, 100 * float(hi) / ref)
    if real:
        band = "praktycznie istotne (>= 0,5%)" if abs(rel) >= PRACTICAL_PCT else "mierzalne, ale pomijalne (< 0,5%)"
    else:
        band = "rownowazne (przedzial w +-0,5%)" if max(abs(rlo), abs(rhi)) < PRACTICAL_PCT else "nierozstrzygniete"
    return {"a": a, "b": b, "seeds": seeds, "diff_bpb_a_minus_b": point, "ci95": [float(lo), float(hi)],
            "per_seed": {s: float(v["weighted"]) for s, v in per_seed.items()},
            "per_domain": {d: {"diff": float(np.mean([per_seed[s]["domains"][d] for s in seeds])),
                               "ci95": [float(x) for x in np.percentile(dom_boots[d], [2.5, 97.5])]} for d in PROFILE},
            "rel_pct": rel, "rel_ci95_pct": [rlo, rhi], "practical": band,
            "verdict": ("a lepszy (mniej bitow)" if point < 0 else "b lepszy") if real else "szum"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-json")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    runs = load(Path(a.results))
    if not runs:
        raise SystemExit("brak wynikow")
    probs = check_equal_bytes(runs)
    print("## Rownosc bajtow:", "OK" if not probs else "NARUSZENIE")
    for p in probs:
        print(" -", p)
    print("\n## BPB per domena (srednia po ziarnach +- rozstep), wazone `publiczne-rowne`, agent osobno")
    print("| tokenizer | ziarna | steps | PL | EN | kod | math | agent | wazone |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t, rs in sorted(runs.items()):
        cells = []
        for d in ("pl", "en", "code", "math", "agent"):
            v = [r["per_domain_bpb"][d] for r in rs.values()]
            cells.append(f"{np.mean(v):.4f} ({max(v) - min(v):.4f})")
        w = [r["weighted_bpb_publiczne_rowne"] for r in rs.values()]
        print(f"| {t} | {len(rs)} | {int(np.mean([r['steps'] for r in rs.values()]))} | " + " | ".join(cells) + f" | {np.mean(w):.4f} ({max(w) - min(w):.4f}) |")
    results = []
    for title, lst in (("Kontrasty glowne (zarejestrowane)", CONTRASTS_PRIMARY), ("Kontrasty informacyjne", CONTRASTS_INFO)):
        print(f"\n## {title}: roznica BPB a - b (ujemna = a lepszy)")
        for x, y in lst:
            if x in runs and y in runs:
                c = contrast(runs, x, y, a.boot)
                results.append(c)
                print(f"- {x} vs {y}: {c['diff_bpb_a_minus_b']:+.4f} [{c['ci95'][0]:+.4f}; {c['ci95'][1]:+.4f}], "
                      f"({c['rel_pct']:+.2f}% [{c['rel_ci95_pct'][0]:+.2f}; {c['rel_ci95_pct'][1]:+.2f}]), "
                      f"ziarna {c['per_seed']} -> {c['verdict']}; {c['practical']}")
    if all(r["_ctxbytes"] for rs in runs.values() for r in rs.values()):
        print("\n## Czulosc: kontekst rowny w bajtach (eval_bytes_ctx.json), wazone BPB: glowny vs rowne bajty")
        for t, rs in sorted(runs.items()):
            m = np.mean([r["weighted_bpb_publiczne_rowne"] for r in rs.values()])
            c = np.mean([r["_ctxbytes"]["weighted_bpb_publiczne_rowne"] for r in rs.values()])
            print(f"- {t}: {m:.4f} -> {c:.4f} (ctx w tokenach {int(np.mean([r['_ctxbytes']['ctx_tokens'] for r in rs.values()]))})")
        order_main = sorted(runs, key=lambda t: np.mean([r["weighted_bpb_publiczne_rowne"] for r in runs[t].values()]))
        order_ctx = sorted(runs, key=lambda t: np.mean([r["_ctxbytes"]["weighted_bpb_publiczne_rowne"] for r in runs[t].values()]))
        print("kolejnosc glowna:", order_main, "| rowne bajty:", order_ctx, "| zgodna:", order_main == order_ctx)
    else:
        print("\n(czulosc kontekstu w bajtach: brak eval_bytes_ctx.json - jeszcze nie wykonana)")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"equal_bytes_problems": probs, "contrasts": results}, indent=1))


if __name__ == "__main__":
    main()
