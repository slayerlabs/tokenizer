"""Download the external evaluation set: `eduagarcia/multilingual_tokenizer_benchmark` at a pinned commit, only our
languages (pl, en, de, es, fr, it) and code, with their FLORES+ parity files; and, for the cross-check of our metrics,
the leaderboard's own result files of a few public tokenizers from `eduagarcia/tokenizer_benchmark_results`; and the
NLTK `punkt_tab` data that the leaderboard's word count uses (checked against a pinned SHA-256).

Everything goes to a new directory of its own (downloaded data is untrusted and never executed); the SHA-256 of
every file is written to <out>/MANIFEST.json and results/bench/download.json.

    code/py.sh code/download_bench_v6.py bench
    code/py.sh code/download_bench_v6.py punkt
    code/py.sh code/download_bench_v6.py results --pattern '*gpt2*'
"""
import argparse
import fnmatch
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

BENCH_REPO, BENCH_REV = "eduagarcia/multilingual_tokenizer_benchmark", "74fa5907af0265f42c09e21379bf21847e066990"
RESULTS_REPO = "eduagarcia/tokenizer_benchmark_results"
LANGS = ("pl", "en", "de", "es", "fr", "it", "code")
BENCH_DIR = K.DATA / "multilingual-tokenizer-benchmark-74fa5907"
RESULTS_DIR = K.DATA / "tokenizer-benchmark-results"
PUNKT_DIR = K.DATA / "nltk-data-punkt_tab"  # leaderboard_v6.NLTK_DATA
PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"  # tokenizers/punkt_tab.zip


def fetch(repo, rev, paths, out):
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in paths:
        local = hf_hub_download(repo, p, repo_type="dataset", revision=rev, local_dir=out)
        files[p] = {"bytes": Path(local).stat().st_size, "sha256": K.sha256(local)}
        print(p, files[p]["sha256"][:16], flush=True)
    manifest = {"repo": repo, "revision": rev, "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("bench", "results", "punkt"))
    ap.add_argument("--pattern", action="append", default=[], help="results: fnmatch patterns of files to fetch")
    ap.add_argument("--list", action="store_true", help="results: only list the repository files")
    args = ap.parse_args()
    if args.what == "punkt":
        import nltk
        assert nltk.download("punkt_tab", download_dir=str(PUNKT_DIR), quiet=True), "nltk.download failed"
        got = K.sha256(PUNKT_DIR / "tokenizers" / "punkt_tab.zip")
        assert got == PUNKT_SHA256, f"punkt_tab.zip sha256 {got} != pinned {PUNKT_SHA256}"
        print("punkt_tab ->", PUNKT_DIR)
        return
    api = HfApi()
    if args.what == "bench":
        tree = [f.path for f in api.list_repo_tree(BENCH_REPO, repo_type="dataset", revision=BENCH_REV, recursive=True)
                if hasattr(f, "size")]
        paths = [p for p in tree if p.split("/")[0] in LANGS] + ["dataset_meta.yaml"]
        m = fetch(BENCH_REPO, BENCH_REV, sorted(paths), BENCH_DIR)
    else:
        rev = api.dataset_info(RESULTS_REPO).sha
        tree = [f.path for f in api.list_repo_tree(RESULTS_REPO, repo_type="dataset", revision=rev, recursive=True)
                if hasattr(f, "size")]
        if args.list:
            print(rev, len(tree))
            print("\n".join(tree))
            return
        paths = [p for p in tree if any(fnmatch.fnmatch(p, pat) for pat in args.pattern)]
        m = fetch(RESULTS_REPO, rev, paths, RESULTS_DIR)
    out = K.RESULTS / "bench" / f"download-{args.what}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print("files:", len(m["files"]), "->", out)


if __name__ == "__main__":
    main()
