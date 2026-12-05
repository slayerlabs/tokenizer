"""Frozen A/B evaluation. Does not train or modify tokenizers or input data.

Run with Python containing numpy (and optionally tiktoken/matplotlib).
The heap encoder implements working.encode's merge order without rescanning
the entire document. Every merge must have inputs older than its output ID.
"""

import argparse
import csv
import hashlib
import heapq
import json
import platform
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from working import build_vocab, decode, encode, load_tokenizer, train_bpe


ROOT = Path(__file__).resolve().parent
SOURCES = ("ethereum", "wikipedia", "wikinews", "general", "all")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encode_heap(text, merges):
    """Merge lowest rule ID first, resolving equal-ID overlaps left to right.

    A newly formed token can only participate in a strictly later rule.
    Therefore processing one occurrence at a time equals working.encode's
    batch merge of every nonoverlapping occurrence of the current rule.
    Stale heap entries are rejected using current adjacency and rule ID.
    """
    tokens = list(text.encode("utf-8"))
    length = len(tokens)
    if length < 2:
        return tokens
    previous = list(range(-1, length - 1))
    following = list(range(1, length)) + [-1]
    active = bytearray(b"\x01") * length
    heap = []
    for left in range(length - 1):
        rule = merges.get((tokens[left], tokens[left + 1]))
        if rule is not None:
            heap.append((rule, left, left + 1))
    heapq.heapify(heap)
    while heap:
        rule, left, right = heapq.heappop(heap)
        if not active[left] or not active[right] or following[left] != right:
            continue
        if merges.get((tokens[left], tokens[right])) != rule:
            continue
        tokens[left] = rule
        active[right] = 0
        after = following[right]
        following[left] = after
        if after != -1:
            previous[after] = left
        before = previous[left]
        for start in (before, left):
            if start == -1:
                continue
            end = following[start]
            if end != -1:
                next_rule = merges.get((tokens[start], tokens[end]))
                if next_rule is not None:
                    heapq.heappush(heap, (next_rule, start, end))
    return [token for token, live in zip(tokens, active) if live]


def validate_models(config):
    models, fingerprints = {}, {}
    for variant in config["variants"]:
        previous = []
        for size in config["vocab_sizes"]:
            label = f"{variant}_{size}"
            folder = ROOT / config["artifacts_folder"] / label
            merges, vocab = load_tokenizer(folder)
            assert len(vocab) == size and len(merges) == size - 256, label
            assert set(vocab) == set(range(size)), label
            assert list(merges.values()) == list(range(256, size)), label
            for token in range(256):
                assert vocab[token] == bytes([token]), label
            for (left, right), token in merges.items():
                assert left < token and right < token, label
                assert vocab[token] == vocab[left] + vocab[right], label
            rows = list(merges.items())
            assert rows[:len(previous)] == previous, label
            previous = rows
            models[label] = (merges, vocab)
            fingerprints[label] = {name: sha256(folder / name) for name in ("merges.json", "vocab.json")}
    return models, fingerprints


def validate_inputs(config):
    manifest_path = ROOT / config["ab_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprints = {}
    for variant, name in config["variants"].items():
        path = ROOT / name
        digest = sha256(path)
        assert digest == manifest["variants"][variant]["sha256"], name
        fingerprints[name] = digest
    test_path = ROOT / config["test_documents"]
    digest = sha256(test_path)
    assert digest == manifest["input_files"]["test"]["sha256"]
    fingerprints[config["test_documents"]] = digest
    documents = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len({doc["id"] for doc in documents}) == len(documents)
    hashes = set()
    for doc in documents:
        actual = hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()
        assert actual == doc["text_sha256"], doc["id"]
        assert actual not in hashes, doc["id"]
        hashes.add(actual)
        assert doc["text"].split(), doc["id"]
    # Recheck full-text and ID separation against current training documents.
    train_path = ROOT / "data/corpus_train.jsonl"
    assert sha256(train_path) == manifest["input_files"]["train"]["sha256"]
    fingerprints["data/corpus_train.jsonl"] = sha256(train_path)
    ids = {doc["id"] for doc in documents}
    with train_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            assert doc["id"] not in ids, doc["id"]
            assert hashlib.sha256(doc["text"].encode("utf-8")).hexdigest() not in hashes, doc["id"]
    for name in (config["case_probes"], config["ab_manifest"], "experiment_config.json", "working.py", "evaluate_bpe.py"):
        fingerprints[name] = sha256(ROOT / name)
    return documents, fingerprints


def probe_spellings(term, operations):
    functions = {"reference": lambda text: text, "lower": str.lower, "upper": str.upper, "title": str.title}
    unique = {}
    for operation in operations:
        spelling = functions[operation](term)
        assert len(spelling.encode("utf-8")) == len(term.encode("utf-8"))
        unique.setdefault(spelling, operation)
    return unique


def check_encoder(models, documents, probes):
    rng = random.Random(42)
    samples = ["", "a", "aaaaaaa", "ababababa", "Zażółć gęślą jaźń 😀\n\t€", "<|endoftext|>"]
    for source in SOURCES[:3]:
        samples += [doc["text"][:1000] for doc in documents if doc["source"] == source][:3]
    samples += ["".join(rng.choices("abc 012ąę🙂\n", k=rng.randrange(1, 150))) for _ in range(30)]
    probe_samples = [context.format(term=spelling)
                     for term in probes["reference_terms"]
                     for spelling in probe_spellings(term, probes["variant_operations"])
                     for context in probes["contexts"]]
    comparisons = 0
    for label, (merges, vocab) in models.items():
        for text in samples + probe_samples:
            actual = encode_heap(text, merges)
            assert actual == encode(text, merges), (label, text)
            assert decode(actual, vocab) == text, (label, text)
            comparisons += 1
    # Independent random training and overlap cases exercise heap invalidation.
    for _ in range(80):
        text = "".join(rng.choices("abc ąę🙂", k=200))
        merges = train_bpe(text, 290)
        vocab = build_vocab(merges)
        for probe in (text, "a" * 51, "ab" * 39, "".join(rng.choices("abc ąę🙂", k=100))):
            actual = encode_heap(probe, merges)
            assert actual == encode(probe, merges)
            assert decode(actual, vocab) == probe
            comparisons += 1
    return {"exact_reference_comparisons": comparisons, "random_training_cases": 80,
            "all_test_documents_roundtrip": True,
            "note": "Exact IDs compared on samples, every case probe and random models; all held-out documents round-trip checked for every A/B tokenizer."}


def group_rows(rows, source):
    if source == "all":
        return rows
    if source == "general":
        return [row for row in rows if row["source"] in ("wikipedia", "wikinews")]
    return [row for row in rows if row["source"] == source]


def aggregate(rows, label, size, seconds):
    summaries = []
    for source in SOURCES:
        subset = group_rows(rows, source)
        tokens = sum(row["tokens"] for row in subset)
        words = sum(row["words"] for row in subset)
        raw_bytes = sum(row["bytes"] for row in subset)
        summaries.append({"tokenizer": label, "vocab_size": size, "source": source,
                          "documents": len(subset), "words": words, "bytes": raw_bytes, "tokens": tokens,
                          "fertility": tokens / words, "bytes_per_token": raw_bytes / tokens,
                          "encoding_seconds_all_documents": seconds})
    return summaries


def paired_h1(rows, config):
    results = []
    for size in config["vocab_sizes"]:
        a = [row for row in rows if row["tokenizer"] == f"A_{size}"]
        b_lookup = {row["document_id"]: row for row in rows if row["tokenizer"] == f"B_{size}"}
        for source in SOURCES:
            subset = group_rows(a, source)
            x = np.array([row["tokens"] for row in subset], dtype=np.float64)
            y = np.array([b_lookup[row["document_id"]]["tokens"] for row in subset], dtype=np.float64)
            assert all(row["words"] == b_lookup[row["document_id"]]["words"] for row in subset)
            # Common word denominator cancels in relative A/B fertility change.
            effect = 100 * (x.sum() - y.sum()) / x.sum()
            rng = np.random.default_rng(config["seed"])
            draws = []
            for start in range(0, config["bootstrap_replicates"], 100):
                count = min(100, config["bootstrap_replicates"] - start)
                indices = rng.integers(0, len(x), size=(count, len(x)))
                xa, yb = x[indices].sum(axis=1), y[indices].sum(axis=1)
                draws.extend((100 * (xa - yb) / xa).tolist())
            alpha = (1 - config["confidence_level"]) / 2
            low, high = np.quantile(draws, (alpha, 1 - alpha))
            verdict = "supports" if low > 0 else "opposite" if high < 0 else "inconclusive"
            results.append({"vocab_size": size, "source": source, "documents": len(x),
                            "relative_fertility_improvement_percent": float(effect),
                            "ci95_low": float(low), "ci95_high": float(high), "verdict": verdict,
                            "primary_h1": size == config["primary_vocab_size"] and source == "ethereum"})
    return results


def evaluate_probes(models, probes, config):
    rows, means = [], {}
    for label, (merges, _) in models.items():
        for term in probes["reference_terms"]:
            penalties = []
            for context_index, context in enumerate(probes["contexts"]):
                reference_count = len(encode_heap(context.format(term=term), merges))
                for spelling, operation in probe_spellings(term, probes["variant_operations"]).items():
                    count = len(encode_heap(context.format(term=spelling), merges))
                    rows.append({"tokenizer": label, "term": term, "context_index": context_index,
                                 "variant_operation": operation, "spelling": spelling, "tokens": count,
                                 "reference_tokens": reference_count, "penalty": count - reference_count})
                    if spelling != term:
                        penalties.append(count - reference_count)
            means[label, term] = float(np.mean(penalties))
    results = []
    for size in config["vocab_sizes"]:
        a = np.array([means[f"A_{size}", term] for term in probes["reference_terms"]])
        b = np.array([means[f"B_{size}", term] for term in probes["reference_terms"]])
        delta = b - a
        rng = np.random.default_rng(config["seed"])
        indices = rng.integers(0, len(delta), size=(config["bootstrap_replicates"], len(delta)))
        draws = delta[indices].mean(axis=1)
        alpha = (1 - config["confidence_level"]) / 2
        low, high = np.quantile(draws, (alpha, 1 - alpha))
        results.append({"vocab_size": size, "terms": len(delta), "mean_penalty_A": float(a.mean()),
                        "mean_penalty_B": float(b.mean()), "effect_B_minus_A": float(delta.mean()),
                        "ci95_low": float(low), "ci95_high": float(high),
                        "verdict": "supports" if low > 0 else "opposite" if high < 0 else "inconclusive",
                        "primary_h2": size == config["primary_vocab_size"]})
    term_rows = [{"vocab_size": size, "term": term, "mean_penalty_A": means[f"A_{size}", term],
                  "mean_penalty_B": means[f"B_{size}", term],
                  "effect_B_minus_A": means[f"B_{size}", term] - means[f"A_{size}", term]}
                 for size in config["vocab_sizes"] for term in probes["reference_terms"]]
    return rows, term_rows, results


def baseline_evaluation(documents, output):
    rows, summaries, statuses = [], [], []
    try:
        import tiktoken
    except ImportError as error:
        return rows, summaries, [{"name": "tiktoken", "status": "unavailable", "error": str(error)}]
    for name in ("cl100k_base", "o200k_base"):
        print(f"Baseline {name}...", flush=True)
        try:
            tokenizer = tiktoken.get_encoding(name)
        except Exception as error:
            statuses.append({"name": name, "status": "unavailable", "error": str(error)})
            continue
        started = perf_counter()
        current = []
        for doc in documents:
            token_ids = tokenizer.encode_ordinary(doc["text"])
            assert tokenizer.decode(token_ids) == doc["text"], (name, doc["id"])
            current.append({"tokenizer": name, "document_id": doc["id"], "source": doc["source"],
                            "words": len(doc["text"].split()), "bytes": len(doc["text"].encode("utf-8")),
                            "tokens": len(token_ids)})
        elapsed = perf_counter() - started
        rows.extend(current)
        summaries.extend(aggregate(current, name, tokenizer.n_vocab, elapsed))
        statuses.append({"name": name, "status": "complete", "tiktoken_version": tiktoken.__version__,
                         "vocab_size_including_special_tokens": tokenizer.n_vocab,
                         "method": "encode_ordinary; no BOS/EOS or chat wrapper"})
    write_csv(output / "baseline_per_document.csv", rows)
    return rows, summaries, statuses


def figures(result, histograms, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {"status": "unavailable", "reason": "matplotlib is not installed; raw histograms are in CSV"}
    sizes = result["configuration"]["vocab_sizes"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for ax, source in zip(axes, SOURCES[:3]):
        for variant, color in (("A", "#3762a5"), ("B", "#c05b24")):
            points = [next(row["fertility"] for row in result["metrics"]
                           if row["tokenizer"] == f"{variant}_{size}" and row["source"] == source) for size in sizes]
            ax.plot(sizes, points, marker="o", label=variant, color=color)
        ax.set_title(source.capitalize())
        ax.set_xlabel("Vocabulary size")
        ax.set_ylabel("Tokens / whitespace-separated word")
        ax.set_xticks(sizes, labels=[str(size) for size in sizes], rotation=30)
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(output / "fertility.svg")
    fig.savefig(output / "fertility.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex="col", sharey="col", constrained_layout=True)
    for row_index, variant in enumerate(("A", "B")):
        for col_index, size in enumerate(sizes):
            ax = axes[row_index, col_index]
            subset = [row for row in histograms if row["tokenizer"] == f"{variant}_{size}"]
            ax.bar([row["token_length_bytes"] for row in subset], [row["vocab_token_types"] for row in subset], color="#3762a5" if variant == "A" else "#c05b24")
            ax.set_title(f"{variant}, vocabulary {size}")
            ax.set_xlabel("Token length (bytes)")
            ax.set_ylabel("Vocabulary token types")
    fig.savefig(output / "token_lengths.svg")
    fig.savefig(output / "token_lengths.png", dpi=160)
    plt.close(fig)
    return {"status": "complete", "files": ["fertility.svg", "token_lengths.svg", "fertility.png", "token_lengths.png"]}


def report(result, output):
    primary = result["configuration"]["primary_vocab_size"]
    h1 = next(row for row in result["h1"] if row["primary_h1"])
    h2 = next(row for row in result["h2"] if row["primary_h2"])
    labels = {"supports": "wsparcie hipotezy", "opposite": "efekt przeciwny hipotezie", "inconclusive": "wynik nierozstrzygający"}
    lines = ["# Wyniki eksperymentu BPE A/B", "", f"Ocena UTC: {result['evaluated_at_utc']}", "",
             "A: teksty ogólne (Wikipedia i Wikinews). B: ten sam rdzeń, z około 4,14% budżetu bajtów zastąpionym dokumentacją Ethereum.", "",
             "## Główne wyniki — słownik 4096", "",
             f"- **H1: {labels[h1['verdict']]}.** Względna poprawa fertility B na Ethereum: **{h1['relative_fertility_improvement_percent']:.3f}%**, 95% CI [{h1['ci95_low']:.3f}%; {h1['ci95_high']:.3f}%]. Dodatnia wartość oznacza mniej tokenów w B.",
             f"- **H2: {labels[h2['verdict']]}.** Różnica średniej kary za inną wielkość liter B − A: **{h2['effect_B_minus_A']:.3f} tokena**, 95% CI [{h2['ci95_low']:.3f}; {h2['ci95_high']:.3f}]. Kara A: {h2['mean_penalty_A']:.3f}; B: {h2['mean_penalty_B']:.3f}.", "",
             "## Fertility i kompresja", "", "Fertility = suma tokenów / suma słów (`str.split()`). Bajty/token = suma bajtów UTF-8 / suma tokenów. Dokumenty kodowane osobno, bez dodawania separatorów i tokenów specjalnych.", "",
             "| Słownik | Źródło | n | Fertility A | Fertility B | Poprawa B (%) | 95% CI (%) | Bajty/token A | Bajty/token B |",
             "|---:|---|---:|---:|---:|---:|---|---:|---:|"]
    for size in result["configuration"]["vocab_sizes"]:
        for source in SOURCES:
            a, b = [next(row for row in result["metrics"] if row["tokenizer"] == f"{v}_{size}" and row["source"] == source) for v in ("A", "B")]
            effect = next(row for row in result["h1"] if row["vocab_size"] == size and row["source"] == source)
            lines.append(f"| {size} | {source} | {a['documents']} | {a['fertility']:.4f} | {b['fertility']:.4f} | {effect['relative_fertility_improvement_percent']:.3f} | [{effect['ci95_low']:.3f}; {effect['ci95_high']:.3f}] | {a['bytes_per_token']:.4f} | {b['bytes_per_token']:.4f} |")
    lines += ["", "General łączy Wikipedię i Wikinews; all obejmuje wszystkie trzy źródła. Nie są to dodatkowe niezależne zbiory.", "",
              "## Wielkość liter", "", "| Słownik | Kara A | Kara B | B − A | 95% CI | Wniosek |", "|---:|---:|---:|---:|---|---|"]
    for row in result["h2"]:
        lines.append(f"| {row['vocab_size']} | {row['mean_penalty_A']:.4f} | {row['mean_penalty_B']:.4f} | {row['effect_B_minus_A']:.4f} | [{row['ci95_low']:.4f}; {row['ci95_high']:.4f}] | {labels[row['verdict']]} |")
    lines += ["", "31 terminów ASCII i trzy konteksty zamrożono przed treningiem. Usunięto powtarzające się warianty pisowni; wariant referencyjny nie wchodzi do średniej kary. Najpierw średnia wariantów i kontekstów w terminie, następnie równa waga terminów.", "",
              "## Tokenizery odniesienia", ""]
    for status in result["baselines"]:
        if status["status"] == "complete":
            lines.append(f"- {status['name']}: wykonano na tych samych dokumentach, `encode_ordinary`, bez narzutu czatu, BOS/EOS i interpretowania znaczników specjalnych.")
        else:
            lines.append(f"- {status['name']}: **nie wykonano** — brak pakietu lub niedostępne pliki słownika; dokładny błąd zapisano w evaluation.json. Nie zastępujemy pomiaru oszacowaniem.")
    baseline_metrics = [row for row in result["metrics"] if row["tokenizer"] in ("cl100k_base", "o200k_base")]
    if baseline_metrics:
        lines += ["", "| Tokenizer | Źródło | Fertility | Bajty/token |", "|---|---|---:|---:|"]
        for row in baseline_metrics:
            lines.append(f"| {row['tokenizer']} | {row['source']} | {row['fertility']:.4f} | {row['bytes_per_token']:.4f} |")
    lines += ["", "Implementacja odniesienia: [OpenAI tiktoken](https://github.com/openai/tiktoken). Tokenizery OpenAI mają inne, znacznie większe słowniki, inne dane i pretokenizację; to punkt odniesienia, nie kontrolowane porównanie treningów.", "",
              "## Rozmiar słownika", "",
              "W badanym zakresie rekomendujemy 4096, jeśli celem jest minimalizacja liczby tokenów na tych zbiorach. Każdy większy słownik jest rozszerzeniem reguł mniejszego, więc liczba tokenów nie może wzrosnąć przy tym sposobie kodowania. Sam spadek fertility nie dowodzi optymalności 4096: nie badano większych słowników, kosztu modelu językowego ani jakości jego odpowiedzi.", "",
              "Dla testów ogólnych wybór A daje krótsze sekwencje; dla odłożonego Ethereum wybór B daje krótsze sekwencje. Łączna metryka all zależy od proporcji źródeł i nie jest uniwersalnym rankingiem tych tokenizerów.", "",
              "Czas treningu według logu podanego przez użytkownika: A 5,18 h, B 4,88 h, razem około 10,06 h. To wartości zaokrąglone z logu, a nie odtworzony pomiar oceny.", "",
              "## Walidacja i odtwarzalność", "",
              f"- {result['validation']['exact_reference_comparisons']} porównań pełnych sekwencji tokenów z `working.encode`, w tym wszystkie zdania prób wielkości liter, próbki trzech źródeł i 80 losowych treningów testowych.",
              "- Wszystkie 1285 dokumentów odtwarzają się bajt w bajt po kodowaniu i dekodowaniu każdym z ośmiu tokenizerów A/B.",
              "- Sprawdzono rozmiary słowników, ciągłość ID, zależności scaleń, zgodność mniejszych słowników z prefiksami większych, sumy SHA-256 wejść i rozłączność testu z treningiem po ID i pełnym tekście.",
              "- Sparowany bootstrap: 2000 replik, seed 42, przedziały percentylowe 95%. H1: losowanie dokumentów z powtórzeniami w obrębie źródła. H2: losowanie terminów z powtórzeniami. Dla każdej komórki inicjalizujemy RNG tym samym seedem.",
              "- Główne testy H1/H2 dotyczą 4096; inne rozmiary i źródła są opisowe, bez korekty na wielokrotne porównania.",
              "- Czasy kodowania obejmują pełne kodowanie, dekodowanie i sprawdzenie odtworzenia; nie należy ich traktować jako czystego benchmarku szybkości ani porównywać bezpośrednio z czasem treningu.", "",
              "## Ograniczenia", "",
              "Test Ethereum obejmuje tylko 23 dokumenty. Źródła i dokumenty nie są niezależną reprezentacją całej polszczyzny ani całego Web3. Wspólne fragmenty i bliskie duplikaty nie zostały całkowicie wykluczone. Bootstrap nie usuwa tych ograniczeń. Test H2 to próby syntetyczne. Wyniki dotyczą kompresji tokenizacji, nie jakości wytrenowanego LLM.", "",
              "## Pliki i ponowne uruchomienie", "",
              "- `evaluation.json`: komplet metryk, CI, status baseline, wersje i sumy kontrolne.",
              "- `per_document.csv`, `metrics.csv`, `h1.csv`: liczniki i agregaty dokumentów.",
              "- `case_probes.csv`, `case_terms.csv`, `h2.csv`: próby wielkości liter i agregaty.",
              "- `token_lengths.csv`: histogram typów słownika i częstości tokenów w teście, według długości w bajtach.",
              "- `fertility.svg`, `token_lengths.svg`: wykresy, jeśli dostępny jest matplotlib.", "",
              "Z katalogu projektu: `python evaluate_bpe.py`. Wymagany numpy; opcjonalnie tiktoken oraz matplotlib. Nie uruchamia ponownie treningów. Aby uzupełnić samo porównanie z OpenAI po pobraniu słowników: `python evaluate_bpe.py --baselines-only`.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines-only", action="store_true", help="Reuse completed A/B results and add/refresh only external baselines.")
    args = parser.parse_args()
    config = json.loads((ROOT / "experiment_config.json").read_text(encoding="utf-8"))
    output = ROOT / config["results_folder"] / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    print("Sprawdzam wejścia, sumy kontrolne i rozłączność testu...", flush=True)
    documents, fingerprints = validate_inputs(config)
    models, artifact_hashes = validate_models(config)
    probes = json.loads((ROOT / config["case_probes"]).read_text(encoding="utf-8"))
    if args.baselines_only:
        result = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        assert result["artifact_sha256"] == artifact_hashes
        for name, digest in fingerprints.items():
            if name != "evaluate_bpe.py":
                assert result["input_sha256"][name] == digest, name
        result["metrics"] = [row for row in result["metrics"] if row["tokenizer"] not in ("cl100k_base", "o200k_base")]
        histograms = list(csv.DictReader((output / "token_lengths.csv").open(encoding="utf-8")))
    else:
        print("Sprawdzam dokładną zgodność szybszego kodowania z working.py...", flush=True)
        validation = check_encoder(models, documents, probes)
        print(f"OK: {validation['exact_reference_comparisons']} zgodnych sekwencji.", flush=True)
        result = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "configuration": config,
                  "input_sha256": fingerprints, "artifact_sha256": artifact_hashes,
                  "python": platform.python_version(), "platform": platform.platform(),
                  "numpy_version": np.__version__, "encoder": "evaluate_bpe.py:encode_heap",
                  "validation": validation, "metrics": []}
        all_rows, histograms = [], []
        for label, (merges, vocab) in models.items():
            print(f"Ocena {label}: {len(documents)} dokumentów...", flush=True)
            before = perf_counter()
            rows, occurrences = [], Counter()
            for index, doc in enumerate(documents):
                token_ids = encode_heap(doc["text"], merges)
                assert decode(token_ids, vocab) == doc["text"], (label, doc["id"])
                occurrences.update(token_ids)
                rows.append({"tokenizer": label, "document_id": doc["id"], "source": doc["source"],
                             "words": len(doc["text"].split()), "bytes": len(doc["text"].encode("utf-8")),
                             "tokens": len(token_ids)})
            elapsed = perf_counter() - before
            print(f"Gotowe {label}: {elapsed:.2f} s", flush=True)
            result["metrics"].extend(aggregate(rows, label, len(vocab), elapsed))
            all_rows.extend(rows)
            types = Counter(len(value) for value in vocab.values())
            frequencies = Counter()
            for token, count in occurrences.items():
                frequencies[len(vocab[token])] += count
            for length in sorted(types):
                histograms.append({"tokenizer": label, "token_length_bytes": length,
                                   "vocab_token_types": types[length], "test_token_occurrences": frequencies[length]})
            write_csv(output / "per_document.csv", all_rows)
        # Prefix expansions must not increase token counts on any individual document.
        lookup = {(row["tokenizer"], row["document_id"]): row["tokens"] for row in all_rows}
        for variant in config["variants"]:
            for doc in documents:
                counts = [lookup[f"{variant}_{size}", doc["id"]] for size in config["vocab_sizes"]]
                assert counts == sorted(counts, reverse=True), (variant, doc["id"])
        result["h1"] = paired_h1(all_rows, config)
        probe_rows, term_rows, result["h2"] = evaluate_probes(models, probes, config)
        write_csv(output / "case_probes.csv", probe_rows)
        write_csv(output / "case_terms.csv", term_rows)
        write_csv(output / "token_lengths.csv", histograms)
        write_csv(output / "h1.csv", result["h1"])
        write_csv(output / "h2.csv", result["h2"])
    _, baseline_metrics, result["baselines"] = baseline_evaluation(documents, output)
    result["metrics"].extend(baseline_metrics)
    result["ab_evaluation_complete"] = True
    result["external_baselines_complete"] = all(status["status"] == "complete" for status in result["baselines"])
    result["last_run_seconds"] = perf_counter() - started
    result["last_run_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "evaluation.json", result)
    write_csv(output / "metrics.csv", result["metrics"])
    result["figures"] = figures(result, histograms, output) if not args.baselines_only else result.get("figures", {})
    report(result, output)
    write_json(output / "evaluation.json", result)
    print("Wyniki:", output, flush=True)
    for hypothesis in ("h1", "h2"):
        print(hypothesis.upper(), [row for row in result[hypothesis] if row.get(f"primary_{hypothesis}")], flush=True)


if __name__ == "__main__":
    main()
