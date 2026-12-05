"""Train A/B using the unchanged workshop BPE, or reuse validated artifacts."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from working import build_vocab, decode, encode, load_tokenizer, save_tokenizer, train_bpe


ROOT = Path(__file__).resolve().parent
PROBE = "Zażółć gęślą jaźń. Ethereum, DeFi, NFT. 😀\n"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_tokenizer(folder, size):
    merges, vocab = load_tokenizer(folder)
    if len(merges) != size - 256 or set(vocab) != set(range(size)):
        raise ValueError(f"Nieprawidłowy rozmiar tokenizera: {folder}")
    if list(merges.values()) != list(range(256, size)) or vocab != build_vocab(merges):
        raise ValueError(f"Nieprawidłowe ID, kolejność scaleń lub słownik: {folder}")
    if any(left >= token or right >= token for (left, right), token in merges.items()):
        raise ValueError(f"Nieprawidłowe zależności scaleń: {folder}")
    if decode(encode(PROBE, merges), vocab) != PROBE:
        raise ValueError(f"Błąd odtworzenia tekstu: {folder}")
    return merges


def check_reuse_provenance(root, config, variant, digest, largest):
    current = {name: file_hash(largest / name) for name in ("merges.json", "vocab.json")}
    metadata_path = root / config["results_folder"] / "training_runs.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        previous = next((row for row in metadata["runs"] if row["variant"] == variant), None)
        if previous is not None:
            expected = previous["artifacts_sha256"].get(str(max(config["vocab_sizes"])))
            if (previous["input_sha256"] != digest or expected != current or
                    previous["implementation_sha256"] != file_hash(root / "working.py")):
                raise ValueError(f"Tokenizery {variant} nie odpowiadają zapisanym danym, kodowi lub sumom. Wymagany jawny ponowny trening (--force).")
            return
    # Original runs predated this CLI; their frozen evaluation carries the hashes.
    evaluation_path = root / config["results_folder"] / "evaluation/evaluation.json"
    if evaluation_path.is_file():
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        if (evaluation.get("artifact_sha256", {}).get(largest.name) == current and
                evaluation["input_sha256"].get(config["variants"][variant]) == digest and
                evaluation["input_sha256"].get("working.py") == file_hash(root / "working.py")):
            return
    raise ValueError(f"Nie można potwierdzić pochodzenia tokenizerów {variant}. Użyj --force, aby wytrenować je na bieżących danych.")


def check_saved_artifacts(root=ROOT):
    """Check saved tokenizers against frozen metadata without requiring corpora."""
    root = Path(root)
    config = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / config["ab_manifest"]).read_text(encoding="utf-8"))
    labels = []
    for variant in config["variants"]:
        maximum = max(config["vocab_sizes"])
        folder = root / config["artifacts_folder"] / f"{variant}_{maximum}"
        merges = checked_tokenizer(folder, maximum)
        check_reuse_provenance(root, config, variant, manifest["variants"][variant]["sha256"], folder)
        for size in config["vocab_sizes"]:
            label = f"{variant}_{size}"
            actual = checked_tokenizer(root / config["artifacts_folder"] / label, size)
            if list(actual.items()) != list(merges.items())[:size - 256]:
                raise ValueError(f"Słownik {label} nie jest prefiksem największego.")
            labels.append(label)
            print(f"{label}: rozmiar, reguły i odtworzenie tekstu OK.", flush=True)
    print(f"Sprawdzono {len(labels)} tokenizerów i ich zapisane pochodzenie. Korpusów nie odczytywano.", flush=True)
    return labels


def run_training(root=ROOT, variants=None, force=False, check_only=False):
    root = Path(root)
    config = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    sizes = config["vocab_sizes"]
    if config["base_vocab_size"] != 256 or sorted(set(sizes)) != sizes or min(sizes) < 256:
        raise ValueError("Konfiguracja musi określać rosnące rozmiary słownika z bazą 256 bajtów.")
    variants = list(variants or config["variants"])
    manifest = json.loads((root / config["ab_manifest"]).read_text(encoding="utf-8"))
    # Validate all selected inputs before writing any tokenizer.
    inputs = {}
    for variant in variants:
        path = root / config["variants"][variant]
        digest = file_hash(path)
        if digest != manifest["variants"][variant]["sha256"]:
            raise ValueError(f"Suma kontrolna danych {variant} nie zgadza się z manifestem.")
        inputs[variant] = (path, digest)
    artifacts = root / config["artifacts_folder"]
    runs = []
    for variant, (path, digest) in inputs.items():
        maximum = max(sizes)
        largest = artifacts / f"{variant}_{maximum}"
        reused = largest.exists() and not force
        elapsed = None
        if reused:
            merges = checked_tokenizer(largest, maximum)
            check_reuse_provenance(root, config, variant, digest, largest)
            print(f"{variant}: używam istniejącego słownika {maximum}.", flush=True)
        elif check_only:
            raise ValueError(f"Brak tokenizera {largest}; uruchom python train_ab.py.")
        else:
            print(f"Start treningu {variant}: słownik {maximum}. Pętla referencyjna nie pokazuje postępu.", flush=True)
            started = perf_counter()
            merges = train_bpe(path.read_bytes().decode("utf-8"), maximum)
            elapsed = perf_counter() - started
            if len(merges) != maximum - 256:
                raise ValueError(f"Za mało scaleń dla {variant}; nie zapisano niepełnego wyniku.")
        prefixes = {}
        for size in sizes:
            prefix = dict(list(merges.items())[:size - 256])
            destination = artifacts / f"{variant}_{size}"
            if destination.exists() and reused:
                existing = checked_tokenizer(destination, size)
                if list(existing.items()) != list(prefix.items()):
                    raise ValueError(f"Słownik {destination} nie jest prefiksem największego.")
            elif check_only:
                raise ValueError(f"Brak słownika {destination}; python train_ab.py odtworzy go z prefiksu.")
            else:
                prefixes[size] = prefix
        # Stage and validate all new prefixes before replacing any artifact files.
        if prefixes:
            artifacts.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=f"{variant}-staging-", dir=artifacts) as temporary:
                for size, prefix in prefixes.items():
                    staging = Path(temporary) / f"{variant}_{size}"
                    save_tokenizer(prefix, build_vocab(prefix), staging)
                    checked_tokenizer(staging, size)
                for size in prefixes:
                    destination = artifacts / f"{variant}_{size}"
                    destination.mkdir(exist_ok=True)
                    for filename in ("merges.json", "vocab.json"):
                        (Path(temporary) / destination.name / filename).replace(destination / filename)
        hashes = {str(size): {filename: file_hash(artifacts / f"{variant}_{size}" / filename)
                             for filename in ("merges.json", "vocab.json")} for size in sizes}
        run = {"variant": variant, "action": "reused" if reused else "trained",
               "restored_prefix_sizes": list(prefixes) if reused else [],
               "training_seconds": elapsed, "input_sha256": digest, "artifacts_sha256": hashes,
               "implementation_sha256": file_hash(root / "working.py")}
        runs.append(run)
        print(f"{variant}: sprawdzono {len(sizes)} słowniki" +
              (f", trening {elapsed / 3600:.2f} h." if elapsed is not None else "."), flush=True)
    if not check_only:
        output = root / config["results_folder"] / "training_runs.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        retained = []
        if output.is_file():
            retained = [row for row in json.loads(output.read_text(encoding="utf-8"))["runs"]
                        if row["variant"] not in variants]
        metadata = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "training_implementation": "working.py:train_bpe",
                    "implementation_sha256": file_hash(root / "working.py"),
                    "configuration_sha256": file_hash(root / "experiment_config.json"),
                    "note": "training_seconds is null for reused tokenizers, not a reconstruction of their original training time.",
                    "runs": retained + runs}
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=("A", "B"), help="Domyślnie A i B, kolejno.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Powtórz trening i zastąp tokenizery; oryginalnie około 10 h łącznie.")
    mode.add_argument("--check-only", action="store_true", help="Sprawdź wejścia i wszystkie słowniki bez zmian plików.")
    mode.add_argument("--artifacts-only", action="store_true", help="Sprawdź zapisane tokenizery bez pobierania lub odczytywania korpusów.")
    args = parser.parse_args()
    try:
        if args.artifacts_only:
            if args.variants:
                parser.error("--artifacts-only sprawdza wszystkie warianty; nie łączy się z --variants")
            check_saved_artifacts()
        else:
            run_training(variants=args.variants, force=args.force, check_only=args.check_only)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Błąd: {error}\n")


if __name__ == "__main__":
    main()
