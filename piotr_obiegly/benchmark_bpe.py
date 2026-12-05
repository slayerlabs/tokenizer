"""Krótki benchmark implementacji referencyjnej, bez oceny na zbiorze testowym."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

from working import build_vocab, decode, encode, train_bpe


CASES = [(100_000, 50), (100_000, 250), (500_000, 50), (1_000_000, 50)]


def read_sample(path, maximum_bytes):
    texts = []
    length = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            text = json.loads(line)["text"]
            texts.append(text)
            length += len(text.encode("utf-8")) + 2
            if length >= maximum_bytes:
                break
    return "\n\n".join(texts).encode("utf-8")[:maximum_bytes].decode("utf-8", errors="ignore")


def benchmark_full(folder, num_merges):
    manifest_path = folder / "data" / "ab_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = {
        "purpose": "Runtime pilot on full A/B inputs; no quality evaluation and no test-set access",
        "implementation": "working.py:train_bpe",
        "implementation_sha256": hashlib.sha256((folder / "working.py").read_bytes()).hexdigest(),
        "ab_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "complete": False,
        "cases": [],
    }
    output = folder / "results" / "benchmark_full.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    for name in ("A", "B"):
        details = manifest["variants"][name]
        path = folder / "data" / details["file"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != details["sha256"]:
            raise ValueError(f"Nieprawidłowa suma wejścia {name}.")
        text = raw.decode("utf-8")
        del raw
        print(f"Wariant {name}: pełne {details['input_bytes']:,} bajtów, {num_merges} scaleń...", flush=True)
        started = perf_counter()
        merges = train_bpe(text, vocab_size=256 + num_merges)
        elapsed = perf_counter() - started
        if len(merges) != num_merges:
            raise AssertionError("Trening zakończył się przed wykonaniem wymaganych scaleń.")
        results["cases"].append({
            "variant": name,
            "input_bytes": details["input_bytes"],
            "input_sha256": details["sha256"],
            "requested_merges": num_merges,
            "actual_merges": len(merges),
            "elapsed_seconds": elapsed,
            "initial_seconds_per_merge": elapsed / num_merges,
        })
        results["complete"] = name == "B"
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(f"{name}: {elapsed:.3f} s, średnio {elapsed / num_merges:.3f} s na początkowe scalenie.", flush=True)
        del text, merges
    print("Wyniki:", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Pomiar czasu prostego BPE, bez oceny na teście.")
    parser.add_argument("--full", action="store_true", help="Zmierz kilka scaleń na pełnych wejściach A/B.")
    parser.add_argument("--merges", type=int, default=5, help="Liczba scaleń w trybie --full.")
    args = parser.parse_args()
    if args.merges <= 0:
        parser.error("--merges musi być dodatnie")
    folder = Path(__file__).parent
    if args.full:
        benchmark_full(folder, args.merges)
        return
    manifest_path = folder / "data" / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = folder / "data" / manifest["splits"]["train"]["file"]
    train_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
    if train_sha != manifest["splits"]["train"]["sha256"]:
        raise ValueError("Suma pliku treningowego nie zgadza się z manifestem.")
    sample = read_sample(train_path, max(size for size, _ in CASES))
    results = {
        "purpose": "Runtime pilot only; no quality evaluation and no test-set access",
        "implementation": "working.py:train_bpe",
        "implementation_sha256": hashlib.sha256((folder / "working.py").read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "train_sha256": train_sha,
        "sample_sha256": hashlib.sha256(sample.encode("utf-8")).hexdigest(),
        "cases": [],
    }
    for maximum_bytes, num_merges in CASES:
        text = sample.encode("utf-8")[:maximum_bytes].decode("utf-8", errors="ignore")
        size = len(text.encode("utf-8"))
        print(f"Próbka {size:,} bajtów; {num_merges} scaleń...", flush=True)
        started = perf_counter()
        merges = train_bpe(text, vocab_size=256 + num_merges)
        elapsed = perf_counter() - started
        vocab = build_vocab(merges)
        probe = "Zażółć gęślą jaźń 🐍"
        if decode(encode(probe, merges), vocab) != probe:
            raise AssertionError("Błąd odtworzenia tekstu w benchmarku.")
        result = {
            "text_bytes": size,
            "requested_merges": num_merges,
            "actual_merges": len(merges),
            "elapsed_seconds": elapsed,
        }
        results["cases"].append(result)
        print(f"Czas: {elapsed:.3f} s", flush=True)
    output = folder / "results" / "benchmark_reference.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wyniki:", output, flush=True)


if __name__ == "__main__":
    main()
