"""Zbuduj porównywalne wejścia A/B do prostej funkcji train_bpe."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


SEPARATOR = b"\n\n"
BUDGET_BYTES = 55_000_000
MINIMUM_TEXT_BYTES = 50_000_000
SOURCES = {"wikipedia", "wikinews", "ethereum"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_records(path, expected_sha):
    data = path.read_bytes()
    if sha256(data) != expected_sha:
        raise ValueError(f"Nieprawidłowa suma kontrolna {path.name}.")
    # Iteracja po LF, nie str.splitlines(): U+2028 może występować wewnątrz JSON.
    return [json.loads(line) for line in data.split(b"\n") if line]


def serialize(records, limit=None):
    """Połącz dokumenty; opcjonalnie przytnij tylko koniec na granicy UTF-8."""
    full = SEPARATOR.join(row["text"].encode("utf-8") for row in records)
    payload = full if limit is None else full[:limit].decode("utf-8", errors="ignore").encode("utf-8")
    references = []
    position = 0
    for index, row in enumerate(records):
        if index:
            position += len(SEPARATOR)
        if position >= len(payload):
            break
        original = row["text"].encode("utf-8")
        used = original[:min(len(original), len(payload) - position)]
        reference = {key: value for key, value in row.items() if key != "text"}
        reference.update({
            "original_text_bytes": len(original),
            "used_text_bytes": len(used),
            "used_text_sha256": sha256(used),
            "truncated": len(used) < len(original),
        })
        references.append(reference)
        position += len(original)
    return payload, references


def describe(payload, references, filename):
    counts = {}
    for row in references:
        source = counts.setdefault(row["source"], {"documents": 0, "text_bytes": 0})
        source["documents"] += 1
        source["text_bytes"] += row["used_text_bytes"]
    text_bytes = sum(row["used_text_bytes"] for row in references)
    return {
        "file": filename,
        "input_bytes": len(payload),
        "document_text_bytes": text_bytes,
        "separator_bytes": len(payload) - text_bytes,
        "documents": len(references),
        "by_source": counts,
        "truncated_documents": [row["id"] for row in references if row["truncated"]],
        "sha256": sha256(payload),
    }


def build_variants(train, test, budget=BUDGET_BYTES, minimum_text_bytes=MINIMUM_TEXT_BYTES):
    general = [row for row in train if row["source"] in {"wikipedia", "wikinews"}]
    ethereum = [row for row in train if row["source"] == "ethereum"]
    if {row["source"] for row in train} != SOURCES:
        raise ValueError("Potrzebne są teksty Wikipedii, Wikinews i Ethereum.")

    ethereum_payload, ethereum_refs = serialize(ethereum)
    core_budget = budget - len(SEPARATOR) - len(ethereum_payload)
    if core_budget <= 0:
        raise ValueError("Budżet jest zbyt mały na dodatek Ethereum i wspólny rdzeń.")

    # Wspólny rdzeń kończy się na granicy całego dokumentu.
    core_count = 0
    core_bytes = 0
    for row in general:
        size = len(row["text"].encode("utf-8")) + (len(SEPARATOR) if core_count else 0)
        if core_bytes + size > core_budget:
            break
        core_bytes += size
        core_count += 1
    if not core_count:
        raise ValueError("Nie udało się utworzyć wspólnego rdzenia.")

    core_payload, core_refs = serialize(general[:core_count])
    general_payload, general_refs = serialize(general[core_count:], limit=len(ethereum_payload))
    if not 0 <= len(ethereum_payload) - len(general_payload) <= 3:
        raise ValueError("Za mało dodatkowych tekstów ogólnych do wyrównania A/B.")

    prefix = core_payload + SEPARATOR
    variants = {
        "A": (prefix + general_payload, core_refs + general_refs),
        "B": (prefix + ethereum_payload, core_refs + ethereum_refs),
    }
    test_ids = {(row["source"], row["id"]) for row in test}
    test_hashes = {sha256(row["text"].encode("utf-8")) for row in test}
    for name, (payload, references) in variants.items():
        if not payload.startswith(prefix) or len(payload) > budget:
            raise ValueError(f"Nieprawidłowy budżet lub wspólny rdzeń wariantu {name}.")
        if sum(row["used_text_bytes"] for row in references) < minimum_text_bytes:
            raise ValueError(f"Wariant {name} ma za mało tekstu po pominięciu separatorów.")
        ids = [(row["source"], row["id"]) for row in references]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Powtarzające się dokumenty w {name}.")
        used_hashes = [row["used_text_sha256"] for row in references]
        if len(used_hashes) != len(set(used_hashes)):
            raise ValueError(f"Powtarzające się teksty w {name}.")
        if test_ids.intersection(ids) or test_hashes.intersection(used_hashes):
            raise ValueError(f"Przeciek dokumentów testowych do wariantu {name}.")

    metadata = {
        "target_input_bytes": budget,
        "minimum_document_text_bytes": minimum_text_bytes,
        "selection_order": "Preserve the frozen, seed-42 corpus_train.jsonl document order within each source group.",
        "separator": "\\n\\n",
        "shared_core": {
            "documents": len(core_refs),
            "input_bytes": len(core_payload),
            "sha256": sha256(core_payload),
            "complete_documents_only": True,
        },
        "replacement": {
            "A": "additional Wikipedia/Wikinews documents",
            "B": "all available training Ethereum documents, without repetitions",
            "A_supplement_bytes": len(general_payload),
            "B_supplement_bytes": len(ethereum_payload),
            "B_ethereum_documents": len(ethereum_refs),
            "input_byte_difference": abs(len(variants["A"][0]) - len(variants["B"][0])),
        },
        "variants": {
            name: describe(payload, references, f"train_{name}.txt")
            for name, (payload, references) in variants.items()
        },
        "provenance_roles": {
            "shared_core": "in both A and B, in listed order",
            "A_supplement": "after shared_core and separator in A only",
            "B_supplement": "after shared_core and separator in B only",
        },
        "test_documents_checked": len(test),
        "test_id_overlap": 0,
        "test_full_text_overlap": 0,
        "limitations": [
            "No guarantee against shared short fragments or near duplicates.",
            "General sources can themselves contain articles about blockchain.",
            "Equal UTF-8 byte budget does not imply equal document or word counts.",
        ],
    }
    provenance = [
        dict(row, selection_role=role)
        for role, references in (
            ("shared_core", core_refs),
            ("A_supplement", general_refs),
            ("B_supplement", ethereum_refs),
        )
        for row in references
    ]
    return {name: payload for name, (payload, _) in variants.items()}, metadata, provenance


def main():
    folder = Path(__file__).parent / "data"
    manifest_path = folder / "corpus_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    records = {}
    for split in ("train", "test"):
        details = manifest["splits"][split]
        records[split] = load_records(folder / details["file"], details["sha256"])
    payloads, metadata, provenance = build_variants(records["train"], records["test"])
    metadata["input_corpus_manifest_sha256"] = sha256(manifest_bytes)
    metadata["input_files"] = {
        split: {"file": manifest["splits"][split]["file"], "sha256": manifest["splits"][split]["sha256"]}
        for split in ("train", "test")
    }

    with TemporaryDirectory(prefix="ab-preparing-", dir=folder) as tmp:
        temporary_folder = Path(tmp)
        for name, payload in payloads.items():
            (temporary_folder / f"train_{name}.txt").write_bytes(payload)
        provenance_path = temporary_folder / "ab_documents.jsonl"
        with provenance_path.open("w", encoding="utf-8", newline="\n") as file:
            for row in provenance:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        metadata["provenance_file"] = provenance_path.name
        metadata["provenance_sha256"] = sha256(provenance_path.read_bytes())
        (temporary_folder / "ab_manifest.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for filename in ("train_A.txt", "train_B.txt", "ab_documents.jsonl", "ab_manifest.json"):
            (temporary_folder / filename).replace(folder / filename)

    for name, details in metadata["variants"].items():
        print(f"{name}: {details['input_bytes']:,} bajtów wejścia, {details['document_text_bytes']:,} bajtów tekstu, {details['documents']} dokumentów.")
    print("Wspólny rdzeń:", metadata["shared_core"]["documents"], "pełnych dokumentów.")
    print("Różnica rozmiarów:", metadata["replacement"]["input_byte_difference"], "bajtów.")
    print("Przeciek dokumentów lub identycznych tekstów z testu: 0.")
    print("Manifest:", folder / "ab_manifest.json")


if __name__ == "__main__":
    main()
