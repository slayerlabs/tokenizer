"""Shared pytest fixtures of the v6 tests: a tiny corpus in the corpus-v3 layout with both val layouts.

    code/py.sh -m pytest code -q
"""
import json
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402

ROW = 100  # characters of every fixture row, so shares come out exact
V2_SOURCE = "c4_pl"  # the v2-copied source of the fixture


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_work: needs the baselines and chat templates of `download.py work`")
    config.addinivalue_line("markers", "needs_data: needs the NLTK punkt_tab of `download_bench_v6.py punkt`")


def pytest_collection_modifyitems(config, items):
    """Skip `needs_work` / `needs_data` tests when the downloads they read are missing."""
    missing = {}
    if not all((K.WORK / d).is_dir() and any((K.WORK / d).iterdir()) for d in ("baselines", "chat_templates")):
        missing["needs_work"] = "GREGA_WORK has no baselines / chat_templates: run `uv run code/download.py work`"
    if not (K.DATA / "nltk-data-punkt_tab" / "tokenizers" / "punkt_tab").is_dir():
        missing["needs_data"] = "no NLTK punkt_tab in GREGA_DATA: run `code/py.sh code/download_bench_v6.py punkt`"
    for item in items:
        for marker, reason in missing.items():
            if marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


def _chat(i, src, n_bodies=2):
    return {"id": f"{src}-{i}", "kind": "chat",
            "bodies": [{"part": p, "text": (f"{src} {i} {p} " * 40)[:ROW // n_bodies]}
                       for p in ("user", "assistant")[:n_bodies]]
            + [{"part": "reasoning", "text": "thinking " * 30}, {"part": "system", "text": "system " * 30}]}


def _doc(i, src, kind="text", config=None):
    r = {"id": f"{src}-{i}", "kind": kind, "text": (f"{src} {config or ''} {i} " * 40)[:ROW]}
    if config:
        r["config"] = config
    return r


def make_corpus(root, sizes):
    """sizes: {(source, config or None): rows in train}. As in corpus v3: c4_pl (a v2-copied source) has its val
    rows both inside the train file (lines listed in val.json) and in data/val; every other source has them only in
    data/val (the new layout)."""
    root = Path(root)
    for split in ("train", "val", "test_id"):
        (root / "data" / split).mkdir(parents=True, exist_ok=True)
    val_json = {"sources": {}}
    by_src = {}
    for (src, cfg), n in sizes.items():
        by_src.setdefault(src, []).append((cfg, n))
    for src, cfgs in by_src.items():
        rows, val_rows = [], []
        for cfg, n in cfgs:
            for i in range(n):
                key = f"{cfg}-{i}" if cfg else i
                if src in ("dataset04", "hermes_agent", "toolbench"):
                    rows.append(_chat(key, src))
                elif src == "mcp_tools":
                    rows.append(_doc(key, src, "tool_definition"))
                else:
                    rows.append(_doc(key, src, config=cfg))
            for i in range(3):
                key = f"val-{cfg}-{i}"
                val_rows.append(_chat(key, src) if src in ("dataset04", "hermes_agent", "toolbench")
                                else _doc(key, src, "tool_definition" if src == "mcp_tools" else "text", cfg))
        if src == V2_SOURCE:  # v2 layout: val rows also inside the train file, their lines listed in val.json
            start = len(rows)
            rows += val_rows
            val_json["sources"][src] = {"lines": list(range(start, len(rows)))}
        else:
            val_json["sources"][src] = {"lines": []}
        (root / "data" / "val" / f"{src}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")
        (root / "data" / "train" / f"{src}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (root / "data" / "test_id" / f"{src}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in val_rows[:1]), encoding="utf-8")
    (root / "val.json").write_text(json.dumps(val_json), encoding="utf-8")
    (root / "bom.json").write_text("{}", encoding="utf-8")
    return root


DEFAULT_SIZES = {("dataset04", None): 30, ("hermes_agent", None): 60, ("mcp_tools", None): 10,
                 ("c4_pl", None): 400, ("fineweb2_pl", None): 400, ("c4_en", None): 300, ("wikipedia_en", None): 300,
                 **{("fineweb2_other", c): 100 for c in ("deu_Latn", "spa_Latn", "fra_Latn", "ita_Latn", "ces_Latn",
                                                         "ukr_Cyrl", "nld_Latn")},
                 **{("stackv2_edu", c): 200 for c in ("py", "md")}}


@pytest.fixture
def tiny_corpus(tmp_path):
    return make_corpus(tmp_path / "corpus", DEFAULT_SIZES)
