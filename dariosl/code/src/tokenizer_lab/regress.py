"""Analiza regresji: co i dlaczego wypadlo gorzej w wariancie wzgledem odniesienia.

Wejscie: CSV per dokument z `tokenizer-eval7 measure` (kolumny tokenizer, domena, dokument, bajty, tokeny), dwa tokenizery
(wariant, odniesienie), dev-sety i `configs/wagi/7osi.json`. Wynik: JSON + raport markdown z

  1. zmiana B/tok per os i per domena z przedzialem bootstrapu (eval7.compare);
  2. dokumenty z najwiekszym wzrostem liczby tokenow (per os) z fragmentem tekstu;
  3. roznica slownikow: tokeny dodane i usuniete (zwykle i superwordy), ich uzycie w dev-secie danej osi
     (udzial w strumieniu tokenow wariantu / odniesienia) i klasy tokenow (slowa, polskie litery, kod, notacje, biale znaki, superwordy);
  4. krotkie "co spowodowalo regres": hipotezy wynikajace z liczb (nie dowod przyczynowy: to korelacje na dev-secie).

Uzycie: tokenizer-regress --csv pd.csv --variant V1 --reference v01 --tokenizer V1=a/tokenizer.json v01=b/tokenizer.json \\
            --out-dir results/V1/regress_vs_v01
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from . import eval7
from .evaluate import bytes_to_unicode, read_docs

MIN_DOCS_RANKING = 30  # domeny z mniejsza liczba dokumentow nie wchodza do rankingu "najgorsza domena" (za duzy szum)
PL_LETTERS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
CODEISH = set("(){}[]=<>;:_\\/|&*#@$%^~`\"'")
_U2B = {v: k for k, v in bytes_to_unicode().items()}


def token_text(s: str) -> str:
    """Tekst tokenu BPE (alfabet bajtow GPT-2 -> UTF-8; niepelne sekwencje jako zamiennik)."""
    return bytes(_U2B[c] for c in s if c in _U2B).decode("utf-8", errors="replace")


def classify(t: str) -> str:
    if not t.strip():
        return "biale znaki z nowa linia" if "\n" in t or "\r" in t else "biale znaki"
    if "\n" in t or "\r" in t:
        return "z nowa linia i trescia"
    if any(c in PL_LETTERS for c in t):
        return "polskie litery"
    if any(ord(c) > 127 for c in t):
        return "inne znaki nie-ASCII"
    if any(c.isdigit() for c in t):
        return "z cyfra"
    core = t.strip(" ")
    if re.fullmatch(r"[A-Za-z]+", core):
        return "slowo"
    if re.fullmatch(r"[^\w\s]+", core):
        return "sama interpunkcja"
    if " " in core:
        return "superword (kilka slow)" if sum(c.isalpha() for c in core) >= 2 else "z interpunkcja i spacja"
    if any(c in CODEISH for c in core):
        return "kod / notacja"
    return "inne"


def vocab_diff(ref: Tokenizer, var: Tokenizer) -> dict:
    """Tokeny zwykle (bez specjalnych) dodane i usuniete: {ids, teksty} wg tekstu tokenu."""
    def regular(tok: Tokenizer) -> dict[str, int]:
        specials = {t["id"] for t in json.loads(tok.to_str()).get("added_tokens", [])}
        return {s: i for s, i in tok.get_vocab().items() if i not in specials}

    r, v = regular(ref), regular(var)
    return {"added": {s: v[s] for s in v.keys() - r.keys()}, "removed": {s: r[s] for s in r.keys() - v.keys()},
            "common": len(r.keys() & v.keys()), "n_ref": len(r), "n_var": len(v)}


def token_counts(tok: Tokenizer, texts: list[str], size: int):
    import numpy as np

    counts = np.zeros(size, dtype=np.int64)
    for e in tok.encode_batch(texts, add_special_tokens=False):
        counts += np.bincount(e.ids, minlength=size)[:size] if e.ids else 0
    return counts


def axis_texts(cfg: dict, paths: dict[str, Path], axis: str, max_docs: int) -> list[str]:
    docs: list[str] = []
    for d in cfg["osie"][axis]:
        docs += read_docs(paths[d])[:max_docs]
    return docs


def class_table(diff_side: dict[str, int], counts, total: int, top: int = 8) -> dict:
    """Klasy tokenow dodanych/usunietych: liczba tokenow slownika, uzycie (tokeny w strumieniu) i udzial strumienia."""
    cls: dict[str, dict] = defaultdict(lambda: {"tokens": 0, "uses": 0, "examples": []})
    ranked = sorted(diff_side.items(), key=lambda kv: -int(counts[kv[1]]))
    for s, i in ranked:
        c = classify(token_text(s))
        e = cls[c]
        e["tokens"] += 1
        e["uses"] += int(counts[i])
        if len(e["examples"]) < 4 and counts[i] > 0:
            e["examples"].append(token_text(s))
    for e in cls.values():
        e["stream_share_pct"] = round(100 * e["uses"] / max(1, total), 3)
    out = dict(sorted(cls.items(), key=lambda kv: -kv[1]["uses"]))
    top_tok = [{"text": token_text(s), "uses": int(counts[i]), "class": classify(token_text(s))} for s, i in ranked[:top] if counts[i] > 0]
    return {"classes": out, "top_tokens": top_tok, "uses_total": int(sum(e["uses"] for e in out.values())),
            "stream_share_pct": round(100 * sum(e["uses"] for e in out.values()) / max(1, total), 3)}


def worst_docs(tab: eval7.Table, cfg: dict, paths: dict[str, Path], var: str, ref: str, top: int = 10) -> dict[str, list]:
    np = tab.np
    out: dict[str, list] = {}
    for ax, doms in cfg["osie"].items():
        rows = []
        for d in doms:
            by, tk_v, ids = tab.d[d][var]
            _, tk_r, _ = tab.d[d][ref]
            diff = tk_v - tk_r
            for j in np.argsort(-diff)[:top]:
                if diff[j] > 0:
                    rows.append((float(diff[j]), d, int(ids[j]), float(by[j]), float(tk_r[j]), float(tk_v[j])))
        rows.sort(reverse=True)
        res = []
        cache: dict[str, list[str]] = {}
        for dtok, d, did, by, tr, tv in rows[:top]:
            docs = cache.setdefault(d, read_docs(paths[d]))
            snippet = docs[did - 1][:90].replace("\n", "\\n") if did - 1 < len(docs) else ""
            res.append({"domain": d, "doc": did, "bytes": by, "tokens_ref": tr, "tokens_var": tv,
                        "d_tokens": dtok, "bpt_ref": round(by / tr, 3), "bpt_var": round(by / tv, 3), "snippet": snippet})
        out[ax] = res
    return out


def analyze(csv_paths: list[Path], var: str, ref: str, var_tok: Path, ref_tok: Path, cfg: dict, root: Path = Path("."),
            max_docs: int = 1500, boots: int = eval7.BOOT) -> dict:
    tab = eval7.Table(csv_paths)
    cmp = eval7.compare(tab, cfg, ref, [var], boots)
    paths = eval7.domain_paths(cfg, root)
    tv, tr = Tokenizer.from_file(str(var_tok)), Tokenizer.from_file(str(ref_tok))
    diff = vocab_diff(tr, tv)
    size_v, size_r = tv.get_vocab_size(), tr.get_vocab_size()
    ax_res: dict[str, dict] = {}
    for ax in cfg["osie"]:
        texts = axis_texts(cfg, paths, ax, max_docs)
        cv, cr = token_counts(tv, texts, size_v + 1), token_counts(tr, texts, size_r + 1)
        nv, nr = int(cv.sum()), int(cr.sum())
        ax_res[ax] = {
            "docs_used": len(texts), "tokens_var": nv, "tokens_ref": nr,
            "added_in_var_stream": class_table(diff["added"], cv, nv),
            "removed_from_ref_stream": class_table(diff["removed"], cr, nr),
        }
    return {"var": var, "ref": ref, "compare": cmp["tokenizers"][var], "ref_score": cmp["tokenizers"][ref]["score"],
            "vocab": {k: (len(v) if isinstance(v, dict) else v) for k, v in diff.items()},
            "axes": ax_res, "worst_docs": worst_docs(tab, cfg, paths, var, ref)}


def hypotheses(res: dict) -> list[str]:
    out = []
    cmp = res["compare"]
    for ax, a in cmp["axes_delta"].items():
        if a["ci"][1] >= 0:
            continue
        info = res["axes"][ax]
        rem, add = info["removed_from_ref_stream"], info["added_in_var_stream"]
        rem_c = next(iter(rem["classes"].items()), None)
        add_c = next(iter(add["classes"].items()), None)
        cands = [d for d, e in cmp["domains_delta"].items() if e["axis"] == ax and e.get("n_docs", 10**9) >= MIN_DOCS_RANKING]
        worst_dom = min(cands or [d for d, e in cmp["domains_delta"].items() if e["axis"] == ax],
                        key=lambda d: cmp["domains_delta"][d]["pct"])
        line = (f"**{ax}** {a['pct']:+.2f}% [{a['ci'][0]:+.2f}; {a['ci'][1]:+.2f}]: najgorsza domena `{worst_dom}` "
                f"({cmp['domains_delta'][worst_dom]['pct']:+.2f}%). Usuniete tokeny stanowily {rem['stream_share_pct']}% strumienia odniesienia")
        if rem_c:
            line += f" (najwiecej: {rem_c[0]}, {rem_c[1]['stream_share_pct']}%, np. {rem_c[1]['examples'][:3]!r})"
        line += f"; dodane stanowia {add['stream_share_pct']}% strumienia wariantu"
        if add_c:
            line += f" (najwiecej: {add_c[0]}, {add_c[1]['stream_share_pct']}%)"
        line += ". Hipoteza: miejsce w slowniku przeszlo z tokenow tej osi do innych; to korelacja na dev-secie, nie dowod."
        out.append(line)
    if not out:
        out.append("Brak osi z regresem istotnym wg bootstrapu (gorna granica przedzialu >= 0 na kazdej osi).")
    return out


def render(res: dict) -> str:
    cmp = res["compare"]
    L = [f"# Regresje: `{res['var']}` wzgledem `{res['ref']}`", "",
         f"Wynik 7 osi: {cmp['score']:.4f} B/tok wobec {res['ref_score']:.4f} ({eval7.fmt(cmp['delta'])}).", "",
         "## Co spowodowalo regres (hipotezy z liczb)", ""]
    L += [f"- {h}" for h in hypotheses(res)]
    L += ["", "## Zmiana per os", "", "| os | B/tok | zmiana [95%] |", "|---|---:|---|"]
    for ax, a in cmp["axes_delta"].items():
        L.append(f"| {ax} | {a['bpt']:.3f} | {eval7.fmt(a)} |")
    L += ["", f"## Domeny (od najgorszej; domeny z mniej niz {MIN_DOCS_RANKING} dok. oznaczone, poza rankingiem hipotez)", "",
          "| domena | os | dok. | zmiana [95%] |", "|---|---|---:|---|"]
    for d, e in sorted(cmp["domains_delta"].items(), key=lambda kv: kv[1]["pct"])[:12]:
        L.append(f"| {d}{' (maly)' if e.get('n_docs', 10**9) < MIN_DOCS_RANKING else ''} | {e['axis']} | {e.get('n_docs', '-')} | {eval7.fmt(e)} |")
    v = res["vocab"]
    L += ["", f"## Roznica slownikow: dodane {v['added']}, usuniete {v['removed']}, wspolne {v['common']}", ""]
    for ax, info in res["axes"].items():
        L += [f"### {ax} ({info['docs_used']} dok., tokeny: wariant {info['tokens_var']}, odniesienie {info['tokens_ref']})", "",
              "| klasa tokenow | usuniete: uzycie w odniesieniu (% strumienia) | dodane: uzycie w wariancie (% strumienia) |", "|---|---:|---:|"]
        rem, add = info["removed_from_ref_stream"]["classes"], info["added_in_var_stream"]["classes"]
        for c in sorted(set(rem) | set(add), key=lambda c: -(rem.get(c, {"uses": 0})["uses"] + add.get(c, {"uses": 0})["uses"]))[:8]:
            L.append(f"| {c} | {rem.get(c, {}).get('stream_share_pct', 0)} ({rem.get(c, {}).get('tokens', 0)} tok.) | "
                     f"{add.get(c, {}).get('stream_share_pct', 0)} ({add.get(c, {}).get('tokens', 0)} tok.) |")
        top_r = ", ".join(f"`{t['text']!r}`x{t['uses']}" for t in info["removed_from_ref_stream"]["top_tokens"][:5])
        top_a = ", ".join(f"`{t['text']!r}`x{t['uses']}" for t in info["added_in_var_stream"]["top_tokens"][:5])
        L += ["", f"Najczesciej uzywane usuniete: {top_r or '-'}", f"Najczesciej uzywane dodane: {top_a or '-'}", ""]
    L += ["## Dokumenty z najwiekszym wzrostem liczby tokenow", ""]
    for ax, rows in res["worst_docs"].items():
        if not rows:
            continue
        L += [f"### {ax}", "", "| domena | dok. | B | tokeny odn. | tokeny war. | B/tok odn. -> war. | poczatek |", "|---|---:|---:|---:|---:|---|---|"]
        for r in rows[:5]:
            L.append(f"| {r['domain']} | {r['doc']} | {r['bytes']:.0f} | {r['tokens_ref']:.0f} | {r['tokens_var']:.0f} | "
                     f"{r['bpt_ref']} -> {r['bpt_var']} | `{r['snippet'][:60]}` |")
        L.append("")
    return "\n".join(L) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analiza regresji wariantu wzgledem odniesienia.")
    p.add_argument("--csv", nargs="+", type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--tokenizer", nargs=2, required=True, metavar="NAZWA=SCIEZKA", help="wariant i odniesienie (kolejnosc: wariant, odniesienie)")
    p.add_argument("--config", type=Path, default=eval7.DEFAULT_CONFIG)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--max-docs", type=int, default=1500, help="dokumentow na domene do liczenia uzycia tokenow")
    p.add_argument("--boots", type=int, default=eval7.BOOT)
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    paths = dict(item.partition("=")[::2] for item in a.tokenizer)
    cfg = eval7.load_config(a.config)
    res = analyze(a.csv, a.variant, a.reference, Path(paths[a.variant]), Path(paths[a.reference]), cfg, a.root, a.max_docs, a.boots)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "regress.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = render(res)
    (a.out_dir / "regress.md").write_text(md, encoding="utf-8")
    print(md, file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
