"""Pobieranie wersjonowanych źródeł korpusu; algorytm BPE jest w working.py."""

import hashlib
import io
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ETHEREUM_COMMIT = "003088abda046e0efd476b4f137c5903bd06d5d1"
ETHEREUM_PL_TREE = "c1d5c660c1863de68a8941d49196690d70ab7431"
ETHEREUM_REPO = "ethereum/ethereum-org-website"
ETHEREUM_PREFIX = "public/content/translations/pl/"
ETHEREUM_TOPICS = {
    "ai-agents", "bridges", "dao", "decentralized-identity", "defi", "desci",
    "developers", "energy-consumption", "ethereum-forks", "gaming", "glossary",
    "governance", "guides", "nft", "payments", "prediction-markets",
    "real-world-assets", "refi", "restaking", "roadmap", "security",
    "smart-contracts", "social-networks", "staking", "web3", "what-are-apps",
    "what-is-ether", "whitepaper", "wrapped-eth", "zero-knowledge-proofs",
}
WIKIPEDIA_BYTES = 1_462_886_095  # Rozmiar pliku w DynaWord v0.2.6.


def get_bytes(url, headers=None, timeout=30):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "tokenizer-course-corpus/1.0", **(headers or {})})
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


class HTTPRangeReader(io.RawIOBase):
    """Seekowalny plik HTTP z lokalnym cache bloków zamiast pełnego downloadu."""

    def __init__(self, url, size, cache_folder, block_size=1_048_576):
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0
        self.block_size = block_size
        self.cache_folder = Path(cache_folder)
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        self.downloaded_bytes = 0
        self.next_progress = 5_000_000

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError("Niepoprawna wartość whence.")
        if position < 0:
            raise ValueError("Pozycja nie może być ujemna.")
        self.position = position
        return self.position

    def _block(self, index):
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        path = self.cache_folder / f"{index:08d}.bin"
        expected_length = end - start + 1
        if path.exists() and path.stat().st_size == expected_length:
            return path.read_bytes()

        # Osobny klucz URL zapobiega współdzieleniu odpowiedzi dla różnych Range.
        request = Request(
            f"{self.url}?download=true&range={start}-{end}",
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "tokenizer-course-corpus/1.0"},
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=30) as response:
                    expected_range = f"bytes {start}-{end}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError("Serwer nie zwrócił żądanego zakresu bajtów Wikipedii.")
                    data = response.read(expected_length + 1)
                if len(data) != expected_length:
                    raise ValueError("Niepełny blok Wikipedii.")
                break
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(path)
        self.downloaded_bytes += len(data)
        if self.downloaded_bytes >= self.next_progress:
            print(f"Wikipedia: pobrano {self.downloaded_bytes / 1_000_000:.1f} MB fragmentów źródła...", flush=True)
            self.next_progress = self.downloaded_bytes + 5_000_000
        return data

    def read(self, size=-1):
        if self.closed:
            raise ValueError("Odczyt zamkniętego pliku.")
        if size is None or size < 0:
            size = max(0, self.size - self.position)
        remaining = max(0, min(size, self.size - self.position))
        parts = []
        while remaining:
            index, offset = divmod(self.position, self.block_size)
            block = self._block(index)
            length = min(remaining, len(block) - offset)
            parts.append(block[offset:offset + length])
            self.position += length
            remaining -= length
        return b"".join(parts)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def shuffle_buffer(records, seed=42, buffer_size=1000):
    rng = random.Random(seed)
    iterator = iter(records)
    buffer = []
    for record in iterator:
        if len(buffer) < buffer_size:
            buffer.append(record)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = record
    rng.shuffle(buffer)
    yield from buffer


def mediawiki_prose(text):
    """Usuń pozostałości znaczników wiki z dokumentów DynaWord."""
    if not re.search(r"\{\{|\[\[|<ref\b|\{\||&(?:nbsp|amp|lt|gt);", text, re.I):
        return text
    import mwparserfromhell

    code = mwparserfromhell.parse(text)
    for tag in reversed(code.filter_tags(recursive=True)):
        if str(tag.tag).strip().lower() in {"ref", "references", "gallery", "math", "table", "pre", "syntaxhighlight", "source"}:
            code.remove(tag)
    for link in reversed(code.filter_wikilinks(recursive=True)):
        namespace = str(link.title).split(":", 1)[0].strip().lower()
        if namespace in {"plik", "file", "grafika", "image", "kategoria", "category"}:
            code.remove(link)
    return code.strip_code(normalize=True, collapse=True)


def wikipedia_records(url, raw_folder, seed=42):
    import pyarrow.parquet as pq

    with HTTPRangeReader(url, WIKIPEDIA_BYTES, Path(raw_folder) / "wikipedia_v0.2.6_blocks") as reader:
        parquet = pq.ParquetFile(reader, pre_buffer=False)
        groups = list(range(parquet.num_row_groups))
        random.Random(seed).shuffle(groups)
        print(f"Wikipedia: {parquet.num_row_groups} grup dokumentów; losuję ich kolejność.", flush=True)
        for batch in parquet.iter_batches(batch_size=256, row_groups=groups, use_threads=False):
            yield from batch.to_pylist()


def markdown_prose(markdown):
    import yaml
    from markdown_it import MarkdownIt

    metadata = {}
    if markdown.startswith("---\n"):
        match = re.match(r"\A---\n(.*?)\n---\s*\n", markdown, re.S)
        if match:
            metadata = yaml.safe_load(match.group(1)) or {}
            markdown = markdown[match.end():]
    parser = MarkdownIt("commonmark").enable("table")
    paragraphs = []
    if metadata.get("title"):
        paragraphs.append(str(metadata["title"]))
    for token in parser.parse(markdown):
        if token.type != "inline":
            continue
        fragments = []
        for child in token.children or []:
            if child.type in {"text", "code_inline"}:
                fragments.append(child.content)
            elif child.type in {"softbreak", "hardbreak"}:
                fragments.append("\n")
        text = re.sub(r"\{#[^}]+\}", "", "".join(fragments)).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs), metadata


def ethereum_records(raw_folder, seed=42):
    folder = Path(raw_folder) / f"ethereum_{ETHEREUM_COMMIT}"
    folder.mkdir(parents=True, exist_ok=True)
    tree_path = folder / "tree.json"
    if not tree_path.exists():
        tree_url = f"https://api.github.com/repos/{ETHEREUM_REPO}/git/trees/{ETHEREUM_PL_TREE}?recursive=1"
        tree = json.loads(get_bytes(tree_url))
        if tree.get("truncated"):
            raise ValueError("Niepełna lista plików Ethereum.")
        tree_path.write_text(json.dumps(tree, ensure_ascii=False), encoding="utf-8")
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    entries = [
        item for item in tree["tree"]
        if item["type"] == "blob" and item["path"].endswith(".md")
        and item["path"].split("/")[0] in ETHEREUM_TOPICS
    ]
    entries.sort(key=lambda item: item["path"])

    def read_entry(entry):
        path = folder / entry["path"]
        full_path = ETHEREUM_PREFIX + entry["path"]
        raw_url = f"https://raw.githubusercontent.com/{ETHEREUM_REPO}/{ETHEREUM_COMMIT}/{full_path}"
        data = path.read_bytes() if path.exists() else None
        blob_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() if data is not None else None
        if blob_hash != entry["sha"]:
            data = get_bytes(raw_url)
            blob_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if blob_hash != entry["sha"]:
                raise ValueError(f"Nieprawidłowa suma pliku Ethereum: {entry['path']}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".md.part")
            temporary.write_bytes(data)
            temporary.replace(path)
        text, metadata = markdown_prose(data.decode("utf-8"))
        words = re.findall(r"\b\w+\b", text.lower())
        polish = {"jest", "się", "oraz", "które", "który", "można", "aby", "dla", "przez", "nie", "lub"}
        # Pomijamy puste dokumenty oraz angielskie strony zastępcze.
        if metadata.get("lang", "pl") != "pl" or sum(word in polish for word in words) < 3:
            return None
        if metadata.get("license") and metadata["license"] != "CC-BY-4.0":
            raise ValueError(f"Osobna licencja wymaga sprawdzenia: {entry['path']}")
        page = entry["path"].removesuffix("index.md").removesuffix(".md")
        url = f"https://ethereum.org/pl/{page}"
        original_author = metadata.get("author") or metadata.get("authors")
        if isinstance(original_author, list):
            original_author = ", ".join(map(str, original_author))
        contributors_url = f"https://github.com/{ETHEREUM_REPO}/commits/{ETHEREUM_COMMIT}/{full_path}"
        return {
            "id": "ethereum_pl:" + entry["path"],
            "text": text,
            "source": "ethereum",
            "license": "CC-BY-4.0",
            "license_url": "https://ethereum.org/terms-of-use/",
            "author": f"{original_author}; ethereum.org contributors (Polish translation)" if original_author else "ethereum.org contributors",
            "author_url": metadata.get("authorLink") or contributors_url,
            "contributors_url": contributors_url,
            "original_source": metadata.get("source"),
            "original_source_url": metadata.get("sourceUrl"),
            "url": url,
            "source_revision": ETHEREUM_COMMIT,
            "source_blob_sha": entry["sha"],
            "created": None,
            "added": "2026-12-04",
        }

    records = []
    print(f"Ethereum: pobieram i oczyszczam {len(entries)} dokumentów...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, record in enumerate(pool.map(read_entry, entries), 1):
            if record:
                records.append(record)
            if index % 50 == 0:
                print(f"Ethereum: przetworzono {index}/{len(entries)} plików...", flush=True)
    random.Random(seed).shuffle(records)
    print(f"Ethereum: zachowano {len(records)} polskich dokumentów.", flush=True)
    yield from records
