import json
from pathlib import Path

# liczenie par tokenów w liście token_ids
def get_pair_counts(token_ids):
    counts = {}
    for pair in zip(token_ids, token_ids[1:]):
        if pair in counts:
            counts[pair] += 1
        else:
            counts[pair] = 1
    return counts

# łączenie par tokenów w liście token_ids
def merge_pair(token_ids, pair, new_id):
    merged = []
    i = 0
    while i < len(token_ids):
        if i < len(token_ids) - 1 and (token_ids[i], token_ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(token_ids[i])
            i += 1
    return merged

# trenowanie modelu BPE na podstawie tekstu i docelowego rozmiaru słownika
def train_bpe(text, vocab_size):
    token_ids = list(text.encode("utf-8"))
    merges = {}
    next_id = 256
    for _ in range(vocab_size - 256):
        pair_counts = get_pair_counts(token_ids)
        if not pair_counts:
            break
        best_pair = max(pair_counts, key=pair_counts.get)
        token_ids = merge_pair(token_ids, best_pair, next_id)
        merges[best_pair] = next_id
        next_id += 1
    return merges

# kodowanie tekstu przy użyciu wytrenowanego modelu BPE
def encode(text, merges):
    token_ids = list(text.encode("utf-8"))
    while len(token_ids) >= 2:
        pair_counts = get_pair_counts(token_ids)
        best_pair = min(pair_counts, key=lambda pair: merges.get(pair, float("inf")))
        if best_pair not in merges:
            break
        token_ids = merge_pair(token_ids, best_pair, merges[best_pair])
    return token_ids

# budowanie słownika tokenów na podstawie wytrenowanego modelu BPE
def build_vocab(merges):
    vocab = {}
    for token_id in range(256):
        vocab[token_id] = bytes([token_id])
    for (left, right), new_id in merges.items():
        vocab[new_id] = vocab[left] + vocab[right]
    return vocab

# dekodowanie tokenów na podstawie słownika tokenów
def decode(token_ids, vocab):
    parts = []
    for token_id in token_ids:
        parts.append(vocab[token_id])
    raw_bytes = b"".join(parts)
    return raw_bytes.decode("utf-8")


# zapisywanie modelu BPE do folderu
def save_tokenizer(merges, vocab, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    merge_rows = []
    for (left, right), new_id in merges.items():
        merge_rows.append([left, right, new_id])

    vocab_hex = {}
    for token_id, token_bytes in vocab.items():
        vocab_hex[token_id] = token_bytes.hex()

    (folder / "merges.json").write_text(
        json.dumps(merge_rows, indent=2),
        encoding="utf-8",
    )

    (folder / "vocab.json").write_text(
        json.dumps(vocab_hex, indent=2),
        encoding="utf-8",
    )

# wczytywanie modelu BPE z folderu
def load_tokenizer(folder):
    folder = Path(folder)

    merge_rows = json.loads(
        (folder / "merges.json").read_text(encoding="utf-8")
    )

    merges = {}
    for left, right, new_id in merge_rows:
        merges[(left, right)] = new_id

    vocab_hex = json.loads(
        (folder / "vocab.json").read_text(encoding="utf-8")
    )

    vocab = {}
    for token_id, hex_value in vocab_hex.items():
        vocab[int(token_id)] = bytes.fromhex(hex_value)

    return merges, vocab