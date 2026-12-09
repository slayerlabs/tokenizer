# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "huggingface_hub==0.36.2",
# ]
# ///
"""Print the current commit SHA of the corpus-v3 upstream repos and the size / LFS SHA-256 of the files we may read."""
import sys

from huggingface_hub import HfApi

api = HfApi()
REPOS = {
    "HuggingFaceFW/fineweb-2": ["data/{l}/train/000_00000.parquet", "data/{l}/test/000_00000.parquet"],
    "common-pile/stackv2_edu_filtered": None,
    "AgenticResourceDiscovery/verified-mcp-tools": None,
}
LANGS = ["deu_Latn", "spa_Latn", "fra_Latn", "ita_Latn", "ces_Latn", "ukr_Cyrl", "nld_Latn", "pol_Latn"]
out = {}
for repo in REPOS:
    info = api.dataset_info(repo)
    out[repo] = {"sha": info.sha, "last_modified": str(info.last_modified), "card_license": (info.card_data or {}).get("license") if info.card_data else None}
    print(repo, out[repo], flush=True)
rev_fw = sys.argv[1] if len(sys.argv) > 1 else out["HuggingFaceFW/fineweb-2"]["sha"]
paths = [p.format(l=l) for l in LANGS for p in REPOS["HuggingFaceFW/fineweb-2"]]
for p in api.get_paths_info("HuggingFaceFW/fineweb-2", paths, repo_type="dataset", revision=rev_fw):
    print("fineweb-2", rev_fw[:12], p.path, p.size, p.lfs.sha256 if p.lfs else None)
for repo in ("common-pile/stackv2_edu_filtered", "AgenticResourceDiscovery/verified-mcp-tools"):
    for p in api.list_repo_tree(repo, repo_type="dataset", revision=out[repo]["sha"], recursive=True):
        if hasattr(p, "size"):
            print(repo.split("/")[1], p.path, p.size, p.lfs.sha256 if getattr(p, "lfs", None) else None)
