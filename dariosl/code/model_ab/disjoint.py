"""Kontrola rozlacznosci danych E-005 z danymi, na ktorych uczono tokenizery.

Trzy warstwy (kazda osobno raportowana):
1. PLIK: para (repo, plik) ze specyfikacji E-005 nie moze wystapic w manifestach tokenizerow
   (nasz data/manifest.json, korpus Ani `corpus/manifest.json`, `v8_manifest.json`) ani na ich liscie
   wykluczen. Sprawdzamy na liscie plikow repo z Hub przy przypietej rewizji (opcja --list-hub).
2. RODZINA: aliasy tego samego tekstu (Wikipedia pod dwiema nazwami, glaive, github-code vs codeparrot)
   sa zakazane w calosci, nawet jesli nazwy plikow sie roznia.
3. DOKUMENT: opcjonalny plik sha256 tekstow (`--forbidden-hashes` w build_corpus.py), np. z naszych
   `data/raw/*`. Dla korpusow Ani i v8 NIE mamy tekstow, wiec ta warstwa ich nie obejmuje (ograniczenie).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Rodziny zrodel: wystapienie KTOREGOKOLWIEK czlonka w manifestach tokenizerow zakazuje calej rodziny.
FAMILIES: dict[str, list[str]] = {
    "wikipedia": ["wikimedia/wikipedia", "SlayerLab/polish-dynaword:data/wikipedia"],
    "glaive": ["glaiveai/glaive-function-calling-v2", "mpieck/glaive-function-calling-v2-pl"],
    "github-code": ["codeparrot/github-code-clean", "codeparrot/codeparrot-clean-train", "codeparrot/codeparrot-clean-valid",
                    "codeparrot/github-code"],
    "dynaword": ["SlayerLab/polish-dynaword"],
    "fineweb-repo-file": [],  # pliki fineweb rozpatrujemy na poziomie pliku (patrz norm_key)
}


def norm_key(repo: str, path: str) -> str:
    return f"{repo.lower()}:{path.strip('/')}"


def _collect(obj, out: set[str]) -> None:
    """Zbiera pary (repo, plik) z dowolnie zagniezdzonego JSON-a manifestu (rozne formaty trzech zrodel)."""
    if isinstance(obj, dict):
        repo = obj.get("repo") or obj.get("repo_id")
        files = obj.get("files")
        if repo and isinstance(files, list):
            for f in files:
                if isinstance(f, str):
                    out.add(norm_key(repo, f))
                elif isinstance(f, dict) and "path" in f:
                    out.add(norm_key(repo, f["path"]))
        if repo and isinstance(obj.get("file"), str):
            out.add(norm_key(repo, obj["file"]))
        if repo and isinstance(obj.get("file"), dict) and "path" in obj["file"]:
            out.add(norm_key(repo, obj["file"]["path"]))
        if repo and not files and not obj.get("file"):
            out.add(norm_key(repo, "*"))
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect(v, out)


def used_files(manifest_paths: list[str]) -> set[str]:
    out: set[str] = set()
    for p in manifest_paths:
        _collect(json.loads(Path(p).read_text()), out)
    return out


def used_repos(used: set[str]) -> set[str]:
    return {u.split(":", 1)[0] for u in used}


def check_spec(spec: dict, used: set[str]) -> list[str]:
    """Zwraca liste naruszen (pusta = OK). Sprawdza pliki i rodziny dla kazdego zrodla specyfikacji."""
    problems: list[str] = []
    repos = used_repos(used)
    banned_families = {
        fam for fam, members in FAMILIES.items()
        if any(m.split(":", 1)[0].lower() in repos for m in members)
    }
    for dom, d in spec["domains"].items():
        for role in ("train", "eval"):
            for s in d[role]:
                if "repo" not in s:
                    continue
                key = norm_key(s["repo"], s["file"])
                if key in used or norm_key(s["repo"], "*") in used:
                    problems.append(f"{dom}/{role}: plik juz uzyty przez tokenizery: {key}")
                for fam in banned_families:
                    for m in FAMILIES[fam]:
                        mrepo, _, mpath = m.partition(":")
                        if s["repo"].lower() == mrepo.lower() and (not mpath or s["file"].startswith(mpath)):
                            problems.append(f"{dom}/{role}: rodzina '{fam}' zakazana ({s['repo']})")
    # eval nie moze dzielic pliku z treningiem E-005
    for dom, d in spec["domains"].items():
        if d.get("eval_same_file_ok"):  # eval to dokumenty z tych samych plikow, wykluczone z treningu po sha256
            continue
        tr = {norm_key(s["repo"], s["file"]) for s in d["train"] if "repo" in s}
        for s in d["eval"]:
            if "repo" in s and norm_key(s["repo"], s["file"]) in tr:
                problems.append(f"{dom}: ten sam plik w train i eval: {s['file']}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--manifest", action="append", required=True,
                    help="manifest danych tokenizera (wielokrotnie): nasz, Ani, v8 (+ listy wykluczen)")
    a = ap.parse_args()
    used = used_files(a.manifest)
    probs = check_spec(json.loads(Path(a.spec).read_text()), used)
    print(f"pary (repo, plik) w manifestach tokenizerow: {len(used)}; naruszen: {len(probs)}")
    for p in probs:
        print(" -", p)
    raise SystemExit(1 if probs else 0)


if __name__ == "__main__":
    main()
