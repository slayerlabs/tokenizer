"""Ocena 7 osi: bajty na token (B/tok) per os, srednia z 7 osi i roznica wzgledem odniesienia z bootstrapem.

Po ludzku. Kazdy tokenizer koduje dev-sety 7 osi (PL, EN, CODE, EU, MATH, CHAT, NOTATION; definicja w
`configs/wagi/7osi.json`). Os to srednia harmoniczna B/tok jej domen z wagami (to samo co "bajty / tokeny" calej osi, gdy
bajty domen sa proporcjonalne do wag). Wynik tokenizera = srednia arytmetyczna z 7 osi. Roznica wzgledem odniesienia
(np. v0.1) ma przedzial 95% z bootstrapu po dokumentach: te same losowania dokumentow dla wszystkich tokenizerow
(parowane), wiec rozrzut wynika z doboru dokumentow, nie z roznicy zestawow.

Dwa kroki:
    tokenizer-eval7 measure --tokenizer v01=ref/v01/tokenizer.json V1=out/V1/tokenizer.json --out pd.csv
    tokenizer-eval7 compare --csv pd.csv --base v01 --variants V1 V2 --json-out cmp.json --md-out cmp.md
Wymaga numpy (extra `eval7`).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_CONFIG = Path("configs/wagi/7osi.json")
BOOT = 2000
SEED = 20261208
AXES = ("PL", "EN", "CODE", "EU", "MATH", "CHAT", "NOTATION")


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for ax, doms in cfg["osie"].items():
        s = sum(doms.values())
        if abs(s - 1.0) > 1e-3:
            raise ValueError(f"wagi osi {ax} nie sumuja sie do 1 ({s})")
    return cfg


def domain_paths(cfg: dict, root: Path = Path(".")) -> dict[str, Path]:
    """domena -> plik jsonl (szukany w katalogach `katalogi_dev`); brak pliku = blad z lista brakujacych."""
    out, missing = {}, []
    for doms in cfg["osie"].values():
        for d in doms:
            for k in cfg["katalogi_dev"]:
                p = root / k / f"{d}.jsonl"
                if p.is_file():
                    out[d] = p
                    break
            else:
                missing.append(d)
    if missing:
        raise SystemExit(f"Brak plikow dev dla domen: {', '.join(missing)} (katalogi: {cfg['katalogi_dev']})")
    return out


class Table:
    """Wyniki per dokument: domena -> tokenizer -> (bajty[], tokeny[], id[])."""

    def __init__(self, csv_paths: list[Path]):
        import numpy as np

        self.np = np
        tmp: dict = defaultdict(lambda: defaultdict(list))
        for p in csv_paths:
            with Path(p).open(encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    tmp[r["domena"]][r["tokenizer"]].append((int(r["dokument"]), int(r["bajty"]), int(r["tokeny"])))
        self.d: dict[str, dict[str, tuple]] = {}
        for dom, tk in tmp.items():
            self.d[dom] = {}
            for t, rows in tk.items():
                rows.sort()
                self.d[dom][t] = (np.array([r[1] for r in rows], float), np.array([r[2] for r in rows], float),
                                  np.array([r[0] for r in rows]))

    def tokenizers(self) -> list[str]:
        return sorted(set.intersection(*[set(v) for v in self.d.values()]))

    def check(self, cfg: dict, names: list[str]) -> None:
        for ax, doms in cfg["osie"].items():
            for d in doms:
                if d not in self.d:
                    raise SystemExit(f"CSV nie ma domeny {d} (os {ax})")
                for t in names:
                    if t not in self.d[d]:
                        raise SystemExit(f"CSV nie ma tokenizera {t} w domenie {d}")
                ids = {tuple(self.d[d][t][2]) for t in names}
                if len(ids) != 1:
                    raise SystemExit(f"domena {d}: tokenizery maja rozne zbiory dokumentow (nie da sie sparowac)")

    def bpt(self, t: str, dom: str) -> float:
        by, tk, _ = self.d[dom][t]
        return float(by.sum() / tk.sum())


def harm(weights: dict[str, float], bpt: dict[str, object]):
    """1 / sum(w / bpt): dziala na liczbach i na tablicach numpy."""
    return 1.0 / sum(w / bpt[d] for d, w in weights.items())


def point_scores(tab: Table, cfg: dict, t: str) -> dict:
    axes = {ax: harm(doms, {d: tab.bpt(t, d) for d in doms}) for ax, doms in cfg["osie"].items()}
    return {"axes": axes, "score": sum(axes.values()) / len(axes)}


def bootstrap(tab: Table, cfg: dict, names: list[str], boots: int = BOOT, seed: int = SEED) -> dict:
    """{tokenizer: {"axes": {ax: (B,)}, "score": (B,), "dom": {dom: (B,)}}} z jednymi losowaniami dla wszystkich."""
    np = tab.np
    rng = np.random.default_rng(seed)
    dom_b: dict[str, dict[str, object]] = {t: {} for t in names}
    for dom in sorted({d for doms in cfg["osie"].values() for d in doms}):
        n = len(tab.d[dom][names[0]][0])
        ix = rng.integers(0, n, size=(boots, n), dtype=np.int32)
        for t in names:
            by, tk, _ = tab.d[dom][t]
            dom_b[t][dom] = by[ix].sum(1) / tk[ix].sum(1)
        del ix
    out = {}
    for t in names:
        axes = {ax: harm(doms, dom_b[t]) for ax, doms in cfg["osie"].items()}
        out[t] = {"axes": axes, "score": sum(axes.values()) / len(axes), "dom": dom_b[t]}
    return out


def pct(a, np) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def compare(tab: Table, cfg: dict, base: str, variants: list[str], boots: int = BOOT, seed: int = SEED) -> dict:
    np = tab.np
    names = [base] + [v for v in variants if v != base]
    tab.check(cfg, names)
    bs = bootstrap(tab, cfg, names, boots, seed)
    pts = {t: point_scores(tab, cfg, t) for t in names}
    res = {"base": base, "boots": boots, "seed": seed, "config": cfg["nazwa"], "tokenizers": {}}
    res["tokenizers"][base] = {"score": pts[base]["score"], "axes": pts[base]["axes"],
                               "domains": {d: tab.bpt(base, d) for doms in cfg["osie"].values() for d in doms}}
    for v in names[1:]:
        rel = bs[v]["score"] / bs[base]["score"] - 1
        axes = {}
        for ax in cfg["osie"]:
            r = bs[v]["axes"][ax] / bs[base]["axes"][ax] - 1
            axes[ax] = {"bpt": pts[v]["axes"][ax], "pct": 100 * (pts[v]["axes"][ax] / pts[base]["axes"][ax] - 1),
                        "ci": [100 * x for x in pct(r, np)]}
        doms = {}
        for ax, dd in cfg["osie"].items():
            for d in dd:
                r = bs[v]["dom"][d] / bs[base]["dom"][d] - 1
                doms[d] = {"axis": ax, "n_docs": int(len(tab.d[d][base][0])), "bpt": tab.bpt(v, d), "pct": 100 * (tab.bpt(v, d) / tab.bpt(base, d) - 1),
                           "ci": [100 * x for x in pct(r, np)]}
        res["tokenizers"][v] = {
            "score": pts[v]["score"], "axes": pts[v]["axes"],
            "delta": {"pct": 100 * (pts[v]["score"] / pts[base]["score"] - 1), "ci": [100 * x for x in pct(rel, np)],
                      "ci_excludes_zero": bool(np.percentile(rel, 2.5) > 0 or np.percentile(rel, 97.5) < 0)},
            "axes_delta": axes, "domains_delta": doms,
            "axes_regressed": [ax for ax, a in axes.items() if a["ci"][1] < 0],
        }
    return res


def fmt(c: dict) -> str:
    return f"{c['pct']:+.2f}% [{c['ci'][0]:+.2f}; {c['ci'][1]:+.2f}]"


def render_md(res: dict) -> str:
    base = res["base"]
    ts = res["tokenizers"]
    axes = list(ts[base]["axes"])
    L = [f"## Ocena 7 osi: odniesienie `{base}` (wynik {ts[base]['score']:.4f} B/tok; bootstrap {res['boots']}, ziarno {res['seed']})", "",
         "| wariant | wynik B/tok | zmiana wzgledem odniesienia [95%] | osie z regresem (CI ponizej 0) |", "|---|---:|---|---|"]
    for v, e in ts.items():
        if v == base:
            continue
        L.append(f"| {v} | {e['score']:.4f} | {fmt(e['delta'])} | {', '.join(e['axes_regressed']) or '-'} |")
    L += ["", "Per os (B/tok i zmiana):", "", "| os | " + f"{base} | " + " | ".join(v for v in ts if v != base) + " |",
          "|---|---:|" + "---|" * (len(ts) - 1)]
    for ax in axes:
        L.append(f"| {ax} | {ts[base]['axes'][ax]:.3f} | " + " | ".join(
            f"{ts[v]['axes'][ax]:.3f} ({fmt(ts[v]['axes_delta'][ax])})" for v in ts if v != base) + " |")
    L += ["", "Per domena (zmiana B/tok):", "", "| domena (os) | " + " | ".join(v for v in ts if v != base) + " |",
          "|---|" + "---|" * (len(ts) - 1)]
    others = [v for v in ts if v != base]
    if others:
        for d, e in ts[others[0]]["domains_delta"].items():
            L.append(f"| {d} ({e['axis']}) | " + " | ".join(fmt(ts[v]["domains_delta"][d]) for v in others) + " |")
    return "\n".join(L) + "\n"


def measure(tokenizers: dict[str, Path], cfg: dict, out: Path, root: Path = Path("."), max_docs: int | None = None) -> int:
    from .evaluate import write_per_doc_csv

    return write_per_doc_csv(tokenizers, domain_paths(cfg, root), out, max_docs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ocena 7 osi (B/tok) z bootstrapem.")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="koduje dev-sety i zapisuje CSV per dokument")
    m.add_argument("--tokenizer", nargs="+", required=True, help="nazwa=sciezka/tokenizer.json")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    m.add_argument("--root", type=Path, default=Path("."))
    m.add_argument("--max-docs", type=int, default=None, help="limit dokumentow na domene (suchy przebieg)")
    c = sub.add_parser("compare", help="wynik 7 osi i roznica wzgledem odniesienia")
    c.add_argument("--csv", nargs="+", type=Path, required=True)
    c.add_argument("--base", required=True)
    c.add_argument("--variants", nargs="+", required=True)
    c.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    c.add_argument("--boots", type=int, default=BOOT)
    c.add_argument("--json-out", type=Path, default=None)
    c.add_argument("--md-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "measure":
        toks = {}
        for item in a.tokenizer:
            name, sep, path = item.partition("=")
            if not sep:
                raise SystemExit(f"--tokenizer wymaga nazwa=sciezka (jest {item!r})")
            toks[name] = Path(path)
        n = measure(toks, cfg, a.out, a.root, a.max_docs)
        print(f"CSV: {a.out} ({n} wierszy)", file=sys.stderr)
        return 0
    tab = Table(a.csv)
    res = compare(tab, cfg, a.base, a.variants, a.boots)
    md = render_md(res)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.md_out:
        a.md_out.parent.mkdir(parents=True, exist_ok=True)
        a.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
