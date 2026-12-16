"""Where a measured tokenizer comes from: a `tokenizer.json` of the `tokenizers` library, loaded from

- a local file, or a directory holding `tokenizer.json`;
- a Hugging Face repo: `[model:|dataset:]owner/name[@revision][:path/in/repo]` (model is the default; without a
  path the repo's root `tokenizer.json` is taken, else its only `*tokenizer.json`);
- a URL: `https://github.com/OWNER/REPO/blob/REV/PATH` (read from raw.githubusercontent.com) or any https URL of the
  file itself; downloaded once into the cache.

`leaderboard_sources(path)` turns the tokenizer list of the Slayer of Tokenizers Leaderboard (`data/leaderboard.json`,
spec v0.4: `repo`, `repo_type` model / dataset / github, `measured_revision`, `source_url`) into such sources, so
every row is measured at the revision the leaderboard pins.
"""
import hashlib
import json
import re
import urllib.request
from pathlib import Path

from formats import sha256

GITHUB_BLOB = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$")
HUB = re.compile(r"^(?:(model|dataset):)?([\w.-]+/[\w.-]+)(?:@([\w.-]+))?(?::(.+))?$")


def raw_url(url):
    """The raw.githubusercontent.com URL of a GitHub `blob` URL; any other URL unchanged."""
    m = GITHUB_BLOB.match(url)
    return f"https://raw.githubusercontent.com/{m[1]}/{m[2]}/{m[3]}/{m[4]}" if m else url


def parse_hub(source):
    """(repo_type, repo, revision or None, path or None) of a Hub source, or None if it is not one."""
    m = HUB.match(source)
    return (m[1] or "model", m[2], m[3], m[4]) if m else None


def _hub_path(repo_type, repo, revision):
    """The repo's root tokenizer.json, else its only *tokenizer.json; fails listing the candidates."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type=repo_type, revision=revision)
    if "tokenizer.json" in files:
        return "tokenizer.json"
    found = [f for f in files if f.endswith("tokenizer.json")]
    if len(found) == 1:
        return found[0]
    raise ValueError(f"{repo_type}:{repo}@{revision}: no single tokenizer.json ({found[:8] or 'none'}); "
                     f"name the file as `{repo_type}:{repo}@{revision}:PATH`")


def fetch(source, cache):
    """(local path of the tokenizer.json, provenance) of a source."""
    p = Path(source).expanduser()
    if p.is_dir():
        p = p / "tokenizer.json"
    if p.is_file():
        return p, {"source": source, "path": str(p)}
    if source.startswith(("https://", "http://")):
        url = raw_url(source)
        p = Path(cache) / "tokenizers" / hashlib.sha256(url.encode()).hexdigest()[:16] / "tokenizer.json"
        if not (p.exists() and COMMIT_IN_URL.search(url)):  # a branch URL can change: fetch it again
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as w:  # noqa: S310 (https only)
                w.write(r.read())
            tmp.replace(p)
        return p, {"source": source, "url": url, "path": str(p)}
    hub = parse_hub(source)
    if hub is None:
        raise ValueError(f"{source}: not a file, a directory, a URL or a Hub repo")
    from huggingface_hub import hf_hub_download
    repo_type, repo, rev, path = hub
    path = path or _hub_path(repo_type, repo, rev)
    p = Path(hf_hub_download(repo, path, repo_type=repo_type, revision=rev))
    snapshot = p.parents[len(Path(path).parts) - 1].name  # snapshots/<commit>/<path>
    return p, {"source": source, "repo_type": repo_type, "repo": repo, "revision": snapshot, "file": path,
               "path": str(p)}


COMMIT_IN_URL = re.compile(r"/[0-9a-f]{40}/")


def load(source, cache):
    """(tokenizers.Tokenizer, provenance); special tokens in the text are encoded as plain text, and the whole text
    is encoded: truncation and padding stored in the file are switched off."""
    from tokenizers import Tokenizer
    p, prov = fetch(source, cache)
    tok = Tokenizer.from_file(str(p))
    tok.encode_special_tokens = True  # chat markup in the text is plain text, never a special token
    tok.no_truncation()  # e.g. a model repo's file cut at its context length would drop the rest of a session
    tok.no_padding()
    prov["sha256"] = sha256(p)
    prov["vocab_size"] = tok.get_vocab_size(with_added_tokens=True)
    return tok, prov


def leaderboard_sources(path, only=None):
    """({leaderboard id: source}, {id: why skipped}) of the tokenizers of a leaderboard.json (spec v0.4), each at
    the revision the leaderboard measured (`measured_revision`, else `revision`)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out, skipped = {}, {}
    for t in data["tokenizers"]:
        if only and t["id"] not in only:
            continue
        rev = t.get("measured_revision") or t["revision"]
        if t["repo_type"] == "github":
            m = GITHUB_BLOB.match(t["source_url"])
            if not m:
                skipped[t["id"]] = f"source_url {t['source_url']!r} is not a GitHub blob URL"
                continue
            out[t["id"]] = f"https://github.com/{m[1]}/{m[2]}/blob/{rev}/{m[4]}"  # the pinned commit
        elif t["repo_type"] in ("model", "dataset"):
            out[t["id"]] = f"{t['repo_type']}:{t['repo']}@{rev}"
        else:
            skipped[t["id"]] = f"repo_type {t['repo_type']!r} is not supported"
    missing = set(only or ()) - set(out) - set(skipped)
    if missing:
        raise ValueError(f"not in {path}: {sorted(missing)}")
    return out, skipped

