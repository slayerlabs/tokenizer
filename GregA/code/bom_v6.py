"""Bill of materials of the published GregA v6 tokenizers: GregA/published/v6.0c/bom-v6.json, from the two training logs, the corpus-v3
`bom.json` and the published files.

    code/py.sh code/bom_v6.py   # reads GREGA_WORK/results/train/c-native-{64k,128k}.json and GREGA_DATA corpus v3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
import regexes_v6 as R  # noqa: E402

PUBLISHED = K.GREGA / "published" / "v6.0c"
RELEASES = {  # published name: (training run, Hugging Face repo)
    "grega-multi-v6.0c-64k": ("c-native-64k", "gangel/grega-multi-v6.0c-64k"),
    "grega-multi-v6.0c-128k": ("c-native-128k", "gangel/grega-multi-v6.0c-128k"),
}
COMMANDS = {
    "c-native-64k": "code/py.sh code/train_v6.py --regex C --vocab 65536 --name c-native-64k",
    "c-native-128k": "code/py.sh code/train_v6.py --regex C --vocab 131072 --drop-fffd --name c-native-128k",
}


def tokenizer_entry(name, run, repo, log):
    path = PUBLISHED / f"{name}.json"
    digest = K.sha256(path)
    assert digest == log["tokenizers"]["output"]["sha256"], (name, digest)
    tok = json.loads(path.read_text(encoding="utf-8"))
    vocab, n_bpe = log["vocab"], len(tok["model"]["vocab"])
    n_super = vocab // 4
    special = tok["added_tokens"]
    assert len(special) == 256 and all(t["special"] for t in special) and special[0]["id"] == n_bpe
    p = log["params"]
    return {
        "file": path.name, "sha256": digest, "huggingface": repo, "vocab": vocab,
        "bpe_ids": f"0..{n_bpe - 1}", "stage1_bpe": n_bpe - n_super, "superwords": n_super,
        "special_block": f"{n_bpe}..{vocab - 1}",
        "library": f"tokenizers {log['tokenizers_version']}, byte-level, no normalizer",
        "training_run": {
            "name": run, "command": COMMANDS[run], "started": log["started"], "python": log["python"],
            "params": {k: p[k] for k in ("regex", "digits", "vocab", "budget", "stage2_every", "final")}
            | {"drop_fffd": bool(p.get("drop_fffd"))},
            "mix": {"budget_chars": log["mix"]["budget"], "selected_keys_blake2b": log["mix"]["selected_keys_blake2b"],
                    "shares": {d: v["share"] for d, v in log["mix"]["shares"].items() if d != "total"},
                    "trained_chars": log["mix"]["shares"]["total"]["chars"]},
            "stage1": {"rows": log["stage1"]["rows"], "chars": log["stage1"]["chars"]},
            "stage2": {"rows": log["stage2"]["rows"], "chars": log["stage2"]["chars"],
                       "every_nth_row": log["stage2"]["every"], "whole_sources": log["stage2"]["small_whole"],
                       "candidates_skipped": log["stage2"]["skipped"]},
            "hf_vs_training_encoder": log["equivalence"],
            "seconds": log["seconds"], "peak_rss_gb": log["peak_rss_gb"],
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(PUBLISHED / "bom-v6.json"))
    args = ap.parse_args()
    logs = {run: json.loads((K.RESULTS / "train" / f"{run}.json").read_text(encoding="utf-8"))
            for run, _ in RELEASES.values()}
    corpus_bom = K.CORPUS / "bom.json"
    cb = json.loads(corpus_bom.read_text(encoding="utf-8"))
    bom_sha = K.sha256(corpus_bom)
    log64 = logs["c-native-64k"]
    for log in logs.values():
        assert log["corpus_bom_sha256"] == bom_sha, "training logs and corpus bom.json differ"
        assert log["regexes"] == log64["regexes"]
    tok64 = json.loads((PUBLISHED / "grega-multi-v6.0c-64k.json").read_text(encoding="utf-8"))
    out = {
        "name": "GregA v6.0c",
        "built": log64["started"][:10],
        "licence": "Apache-2.0",
        "tokenizers": {n: tokenizer_entry(n, run, repo, logs[run]) for n, (run, repo) in RELEASES.items()},
        "special_block": {
            "layout": "the whole 256-id block of SlayerLab/slayer-tokenizer-v9.1 (same names and order), all special",
            "source_sha256": log64["tokenizers"]["special_block_source"]["sha256"],
            "tokens": [t["content"] for t in tok64["added_tokens"]],
        },
        "regex": {
            "stage1": log64["regexes"]["stage1"],
            "stage2_and_inference": log64["regexes"]["stage2"],
            "training_only_newline_split": log64["regexes"]["train_nl_split"],
            "notes": "variant C (needs a llama.cpp pre-tokenizer patch); digits in groups of 3 from the right; no token "
                     "crosses a newline; the final tokenizer.json holds the stage-2 regex alone",
            "variants_compared": {k: {"stage2": R.variant(k)["stage2"], "llama_cpp_pretype": R.variant(k)["pretype"]}
                                  for k in ("A", "B", "C")},
        },
        "training_text": {
            "agent_sources": "message bodies only (user, assistant, tool-call arguments, tool results), JSON escapes "
                             "decoded; no system prompts, no reasoning, no chat format",
            "tool_definitions": "MCP tool schemas as plain JSON, natural proportion",
            "plain_sources": "text as is",
            "superword_filter": "a stage-2 merge is kept only if it occurs in rows of at least 10 groups (session, "
                                "task, server; Codex by project)",
            "val": "design runs: corpus-v3 val rows left out of training",
        },
        "corpus": {
            "name": "Slayer tokenizer corpus v3",
            "bom_sha256": bom_sha,
            "built": cb.get("built"),
            "builder": "GregA/code: build_corpus.py (v1), build_corpus_v2.py (v2), download.py + build_v3.py (v3)",
        },
        "sources": {s: {k: v[k] for k in ("domain", "origin", "revision", "licence") if k in v}
                    for s, v in cb["sources"].items()},
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
