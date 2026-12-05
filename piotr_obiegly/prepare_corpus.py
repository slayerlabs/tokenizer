import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset

from corpus_sources import ETHEREUM_COMMIT, ethereum_records, mediawiki_prose, shuffle_buffer, wikipedia_records


REVISION = "v0.2.6"
SEED = 42
SHUFFLE_BUFFER_SIZE = 1000
TRAIN_TARGET_BYTES = 20_000_000
TEST_TARGET_BYTES = 1_000_000
URL = (
    "https://huggingface.co/datasets/SlayerLab/polish-dynaword/"
    f"resolve/{REVISION}/data/wikinews/wikinews.parquet"
)


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def choose_split(fingerprint):
    # Ten sam oczyszczony tekst zawsze trafia do tej samej części.
    digest = hashlib.sha256(f"{SEED}:{fingerprint}".encode("ascii")).hexdigest()
    return "test" if int(digest[:8], 16) % 10 == 0 else "train"


def prepare_source(
    source,
    records,
    output_folder,
    train_target_bytes=TRAIN_TARGET_BYTES,
    test_target_bytes=TEST_TARGET_BYTES,
    exhaust_source=False,
    source_info=None,
):
    if not exhaust_source and (train_target_bytes <= 0 or test_target_bytes <= 0):
        raise ValueError("Docelowe rozmiary treningu i testu muszą być dodatnie.")

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    targets = {"train": train_target_bytes, "test": test_target_bytes}
    stats = {
        "dataset": "SlayerLab/polish-dynaword",
        "revision": REVISION,
        "source": source,
        "source_url": URL,
        "seed": SEED,
        "shuffle_buffer_size": SHUFFLE_BUFFER_SIZE,
        "sampling": "streaming buffer shuffle; not a full-corpus random permutation",
        "split_method": "SHA256(seed:text_sha256), first 8 hex digits modulo 10; 0 = test",
        "deduplication": "exact cleaned-text SHA256, across both splits",
        "cleaning": ["Unicode NFC", "LF line endings", "collapse spaces and tabs", "at most two consecutive newlines", "strip"],
        "wiki_cleaning": "remove residual templates, refs, media/category links, tables and code; drop unresolved wiki markup" if source in {"wikipedia", "wikinews"} else None,
        "exhaust_source": exhaust_source,
        "read": 0,
        "dropped_empty": 0,
        "dropped_duplicate": 0,
        "dropped_markup": 0,
        "skipped_full_split": 0,
        "splits": {
            name: {
                "file": f"{source}_{name}.jsonl",
                "documents": 0,
                "text_bytes": 0,
                "target_text_bytes": target,
                "licenses": Counter(),
            }
            for name, target in targets.items()
        },
    }
    stats.update(source_info or {})
    seen = set()
    file_hashes = {name: hashlib.sha256() for name in targets}

    # Wyniki zastępujemy dopiero po uzbieraniu obu wymaganych części.
    with TemporaryDirectory(prefix=f"{source}-preparing-", dir=output_folder) as tmp:
        temporary_folder = Path(tmp)
        paths = {
            name: temporary_folder / details["file"]
            for name, details in stats["splits"].items()
        }
        print(f"{source}: przygotowuję trening oraz test...", flush=True)

        with paths["train"].open("w", encoding="utf-8", newline="\n") as train_file, paths["test"].open("w", encoding="utf-8", newline="\n") as test_file:
            files = {"train": train_file, "test": test_file}
            for record in records:
                stats["read"] += 1
                text = record["text"]
                if source in {"wikipedia", "wikinews"}:
                    text = mediawiki_prose(text)
                    if re.search(r"\{\{|\[\[|<ref\b|\{\|", text, re.I):
                        stats["dropped_markup"] += 1
                        continue
                text = clean_text(text)
                if not text:
                    stats["dropped_empty"] += 1
                    continue

                fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if fingerprint in seen:
                    stats["dropped_duplicate"] += 1
                    continue
                seen.add(fingerprint)

                split = choose_split(fingerprint)
                details = stats["splits"][split]
                if not exhaust_source and details["text_bytes"] >= targets[split]:
                    stats["skipped_full_split"] += 1
                    continue

                for field in ("id", "source", "license", "author"):
                    if not isinstance(record.get(field), str) or not record[field].strip():
                        raise ValueError(f"Brak metadanych {field!r} w rekordzie {record.get('id')!r}.")
                if record["source"] != source:
                    raise ValueError(f"Nieoczekiwane źródło: {record['source']!r}.")

                document = dict(record)
                document["text"] = text
                document["text_sha256"] = fingerprint
                # Licznik z DynaWord nie pochodzi z naszego tokenizera.
                if "token_count" in document:
                    document["source_token_count"] = document.pop("token_count")

                line = json.dumps(document, ensure_ascii=False) + "\n"
                files[split].write(line)
                file_hashes[split].update(line.encode("utf-8"))
                details["documents"] += 1
                details["text_bytes"] += len(text.encode("utf-8"))
                details["licenses"][document["license"]] += 1

                if stats["read"] % 500 == 0:
                    print(
                        f"{source}: dokumenty: {stats['read']} | "
                        f"trening: {stats['splits']['train']['text_bytes'] / 1_000_000:.2f} MB | "
                        f"test: {stats['splits']['test']['text_bytes'] / 1_000_000:.2f} MB",
                        flush=True,
                    )

                if not exhaust_source and all(stats["splits"][name]["text_bytes"] >= target for name, target in targets.items()):
                    break

        for name, details in stats["splits"].items():
            if details["text_bytes"] < targets[name] or details["documents"] == 0:
                raise ValueError(
                    f"Za mało danych dla {name}: {details['text_bytes']} z wymaganych "
                    f"{targets[name]} bajtów. Gotowe pliki nie zostały zastąpione."
                )
            details["sha256"] = file_hashes[name].hexdigest()
            details["licenses"] = dict(details["licenses"])

        stats_path = temporary_folder / f"{source}_stats.json"
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in [*paths.values(), stats_path]:
            path.replace(output_folder / path.name)

    for name, details in stats["splits"].items():
        print(f"{name}: {details['documents']} dokumentów, {details['text_bytes'] / 1_000_000:.3f} MB tekstu", flush=True)
    print("Zapisano pliki w:", output_folder.resolve(), flush=True)
    return stats


def prepare_wikinews(records, output_folder, train_target_bytes=TRAIN_TARGET_BYTES, test_target_bytes=TEST_TARGET_BYTES):
    return prepare_source("wikinews", records, output_folder, train_target_bytes, test_target_bytes)


def run_wikinews(output_folder):
    local_source = output_folder / "raw" / f"wikinews_{REVISION}.parquet"
    data_source = str(local_source) if local_source.is_file() else URL
    print(
        "Wczytuję lokalny plik źródłowy Wikinews..."
        if local_source.is_file()
        else "Łączę się z DynaWord (Wikinews)...",
        flush=True,
    )
    dataset = load_dataset(
        "parquet",
        data_files=data_source,
        split="train",
        streaming=True,
        cache_dir=str(output_folder / "download_cache"),
    )
    dataset = dataset.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER_SIZE)
    prepare_wikinews(dataset, output_folder)


def run_wikipedia(output_folder):
    url = URL.replace("/wikinews/wikinews.parquet", "/wikipedia/wikipedia.parquet")
    records = shuffle_buffer(
        wikipedia_records(url, output_folder / "raw", seed=SEED),
        seed=SEED,
        buffer_size=SHUFFLE_BUFFER_SIZE,
    )
    prepare_source(
        "wikipedia", records, output_folder, 35_000_000, 1_000_000,
        source_info={
            "source_url": url,
            "sampling": "seeded row-group permutation plus Python random streaming-buffer shuffle",
        },
    )


def run_ethereum(output_folder):
    prepare_source(
        "ethereum", ethereum_records(output_folder / "raw", seed=SEED), output_folder,
        train_target_bytes=0, test_target_bytes=0, exhaust_source=True,
        source_info={
            "dataset": "ethereum/ethereum-org-website",
            "revision": ETHEREUM_COMMIT,
            "source_url": f"https://github.com/ethereum/ethereum-org-website/tree/{ETHEREUM_COMMIT}/public/content/translations/pl",
            "sampling": "all selected Polish topic documents, seeded full document shuffle",
            "shuffle_buffer_size": None,
            "extra_cleaning": "Markdown prose only; skip fenced code, images, frontmatter and link URLs; preserve inline code/terms",
            "language_filter": "lang=pl (or absent), at least three occurrences of selected Polish function words",
            "license_url": "https://ethereum.org/terms-of-use/",
        },
    )


def combine_corpus(output_folder, minimum_train_bytes=50_000_000):
    output_folder = Path(output_folder)
    documents = {"train": [], "test": []}
    seen = {}
    ids = set()
    dropped_duplicates = 0
    source_stats = {}

    for source in ("wikinews", "wikipedia", "ethereum"):
        stats_path = output_folder / f"{source}_stats.json"
        details = json.loads(stats_path.read_text(encoding="utf-8"))
        source_stats[source] = {
            "stats_file": stats_path.name,
            "sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest(),
            "dataset": details["dataset"],
            "revision": details["revision"],
            "source_url": details["source_url"],
        }
        for split in documents:
            path = output_folder / details["splits"][split]["file"]
            digest = hashlib.sha256()
            with path.open("rb") as file:
                for line in file:
                    digest.update(line)
                    record = json.loads(line)
                    text = record["text"]
                    fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if record["text_sha256"] != fingerprint or choose_split(fingerprint) != split:
                        raise ValueError(f"Nieprawidłowy tekst lub podział: {record['id']}")
                    if fingerprint in seen:
                        if seen[fingerprint] != split:
                            raise ValueError("Ten sam tekst występuje w treningu i teście.")
                        dropped_duplicates += 1
                        continue
                    key = (source, record["id"])
                    if key in ids:
                        raise ValueError(f"Powtarzające się ID: {key}")
                    if record["source"] != source:
                        raise ValueError(f"Nieprawidłowe źródło dokumentu: {record['id']}")
                    seen[fingerprint] = split
                    ids.add(key)
                    documents[split].append(record)
            if digest.hexdigest() != details["splits"][split]["sha256"]:
                raise ValueError(f"Nieprawidłowa suma pliku {path.name}.")

    train_bytes = sum(len(row["text"].encode("utf-8")) for row in documents["train"])
    if train_bytes < minimum_train_bytes:
        raise ValueError("Po globalnej deduplikacji trening ma mniej niż wymagane 50 MB.")

    manifest = {
        "domain": "Polish encyclopedic prose, news and Ethereum/Web3 documentation",
        "seed": SEED,
        "units": "decimal MB; text UTF-8 bytes only, excluding metadata and JSON",
        "deduplication": "exact cleaned-text SHA256 across all sources and both splits; not near-duplicate removal",
        "split_method": "content-hash split, full documents; no document crosses train/test",
        "minimum_train_bytes": minimum_train_bytes,
        "dropped_cross_source_duplicates": dropped_duplicates,
        "sources": source_stats,
        "splits": {},
    }
    with TemporaryDirectory(prefix="corpus-combining-", dir=output_folder) as tmp:
        temporary_folder = Path(tmp)
        for split, rows in documents.items():
            random.Random(SEED).shuffle(rows)
            path = temporary_folder / f"corpus_{split}.jsonl"
            digest = hashlib.sha256()
            by_source = {}
            with path.open("wb") as file:
                for row in rows:
                    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                    file.write(data)
                    digest.update(data)
                    counts = by_source.setdefault(row["source"], {"documents": 0, "text_bytes": 0})
                    counts["documents"] += 1
                    counts["text_bytes"] += len(row["text"].encode("utf-8"))
            manifest["splits"][split] = {
                "file": path.name,
                "documents": len(rows),
                "text_bytes": sum(counts["text_bytes"] for counts in by_source.values()),
                "by_source": by_source,
                "sha256": digest.hexdigest(),
            }
        manifest_path = temporary_folder / "corpus_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for filename in ("corpus_train.jsonl", "corpus_test.jsonl", "corpus_manifest.json"):
            (temporary_folder / filename).replace(output_folder / filename)
    print("Korpus mieszany gotowy:", flush=True)
    for split, counts in manifest["splits"].items():
        print(f"{split}: {counts['documents']} dokumentów, {counts['text_bytes'] / 1_000_000:.3f} MB tekstu", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Przygotuj polski korpus mieszany z osobnym testem.")
    parser.add_argument("--source", choices=("all", "wikinews", "wikipedia", "ethereum", "combine"), default="all")
    args = parser.parse_args()
    output_folder = Path(__file__).parent / "data"
    output_folder.mkdir(parents=True, exist_ok=True)
    if args.source in {"all", "wikinews"}:
        run_wikinews(output_folder)
    if args.source in {"all", "wikipedia"}:
        run_wikipedia(output_folder)
    if args.source in {"all", "ethereum"}:
        run_ethereum(output_folder)
    if args.source in {"all", "combine"}:
        combine_corpus(output_folder)


if __name__ == "__main__":
    main()
