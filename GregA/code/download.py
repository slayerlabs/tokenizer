# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "huggingface_hub==0.36.2",
# ]
# ///
"""Download the files corpus v3 reads whole into the normal Hugging Face cache, at pinned revisions, and check that
each file's local SHA-256 equals the LFS SHA-256 the Hub reports. FineWeb-2 is not downloaded: build_v3.py reads its
parquet row groups over HTTP range requests (a train shard is 4.8 GB, we need about 3% of it).

    uv run code/download.py small     # verified-mcp-tools and the cards (about 50 MB)
    uv run code/download.py stack     # the 10 stackv2_edu_filtered shards (about 9.4 GB)
    uv run code/download.py work      # baselines and chat templates into GREGA_WORK (about 40 MB)
"""
import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
import sources as S  # noqa: E402

# GREGA_WORK files from Hub model repos: <dir>: (repo, revision, {local name: (file in the repo, sha256)})
WORK_FILES = {
    "chat_templates/lfm2-1.2B-40f3da0d": ("LiquidAI/LFM2-1.2B", "40f3da0d0164913923aee9462c23077868b816a3", {
        "LICENSE": ("LICENSE", "61d7e939a05911c765b7e98ffaa1ab5ca6c0174a65350766c25cb10197d19fc8"),
        "chat_template.jinja": ("chat_template.jinja", "5504d163d879bfb6fd4135b7fa3d56768b2e69dd718338f7b146750289f46ab0"),
        "special_tokens_map.json": ("special_tokens_map.json", "742aefe2b7dec496e8caffdba03a75d0c1a9925d53bd3f3e0d388c96b591b6f4"),
        "tokenizer.json": ("tokenizer.json", "98cff83b4f6d7e9d8929bebc62b07e92cf1b3f99c80d16bafe8b84a75448f40b"),
        "tokenizer_config.json": ("tokenizer_config.json", "63ced8ee8627fa4b0638c4c057351f00fb4e332ca2327a9a00eecc5978e84835"),
    }),
    "chat_templates/lfm3-1.7B-f382538c": ("LiquidAI/LFM3-1.7B", "f382538cba9c99c6706a608e91c567c7b530b751", {
        "LICENSE": ("LICENSE", "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"),
        "chat_template.jinja": ("chat_template.jinja", "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"),
        "special_tokens_map.json": ("special_tokens_map.json", "7946f864cbfb62a1b041bda937244210a1a87f4a6cab3a48b791131b2cd57f88"),
        "tokenizer.json": ("tokenizer.json", "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"),
        "tokenizer_config.json": ("tokenizer_config.json", "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457"),
    }),
    "chat_templates/slayer-chatml-hermes": ("SlayerLab/Slayer1B-1.10-Instruct-30.11", "53d5fc64c7ef304c458d45a697c5287c939d22b6", {
        "chatfmt.py": ("chatfmt.py", "cdde2be3bcc7e87ac529395dac914ffeb5d1f1b8ec6aaeede824e28751919ef2"),
        "slayer-tokenizer.json": ("tokenizer.json", "0640d3bd3674d7a6e59c540d945a2ad275a12e1bcaeb6007c37a90751f9815dd"),
    }),
    "baselines/arek-v9.1-64k": ("SlayerLab/slayer-tokenizer-v9.1-64k", "80ad42c77e6eb6e70dbbc487bd4f5f60f40d0a77", {
        "special_tokens_map.json": ("special_tokens_map.json", "dc55d529964049e1caa5247dc3b318fb833a9eddc8d8d61914715314211354c8"),
        "tokenizer.json": ("tokenizer.json", "1088a8609d6b16e5399ab99ae79c907c8408db9958558ef7c11200c90ade224d"),
        "tokenizer_config.json": ("tokenizer_config.json", "6b4ab94763136b904762f194de3645a1e6cac446712a3d54d2bf6ded648b2297"),
    }),
    "baselines/arek-v9.1-128k": ("SlayerLab/slayer-tokenizer-v9.1-128k", "4bc40642d62d02d486d62ec102cffafa0f95c17f", {
        "special_tokens_map.json": ("special_tokens_map.json", "dc55d529964049e1caa5247dc3b318fb833a9eddc8d8d61914715314211354c8"),
        "tokenizer.json": ("tokenizer.json", "e2637af23648144a486cf602cff3c8ea6ebc22cdfd5b2e78021afe72f03ae04b"),
        "tokenizer_config.json": ("tokenizer_config.json", "6b4ab94763136b904762f194de3645a1e6cac446712a3d54d2bf6ded648b2297"),
    }),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def get(repo, rev, files):
    api = HfApi()
    info = {p.path: p for p in api.get_paths_info(repo, files, repo_type="dataset", revision=rev)}
    for f in files:
        path = hf_hub_download(repo, f, repo_type="dataset", revision=rev)
        local = sha256(path)
        lfs = info[f].lfs.sha256 if info[f].lfs else None
        assert lfs in (None, local), (f, lfs, local)
        print(repo, f, info[f].size, local, "lfs-ok" if lfs else "not-lfs", path, flush=True)


def get_work():
    """Copy the pinned baseline tokenizers and chat-template files into GREGA_WORK and check every SHA-256."""
    for d, (repo, rev, files) in WORK_FILES.items():
        dst = K.WORK / d
        dst.mkdir(parents=True, exist_ok=True)
        for name, (src, digest) in files.items():
            path = hf_hub_download(repo, src, revision=rev)
            assert sha256(path) == digest, (repo, src, sha256(path), digest)
            shutil.copyfile(path, dst / name)
            print(d, name, digest[:16], flush=True)
        if d.startswith("baselines/"):
            (dst / "REVISION").write_text(f"{repo} {rev}\n", encoding="utf-8")


def main():
    what = sys.argv[1:] or ["small"]
    bad = set(what) - {"small", "stack", "work"}
    assert not bad, f"unknown: {sorted(bad)} (use small, stack, work)"
    if "small" in what:
        get(S.MCP_REPO, S.MCP_REV, ["README.md", "tools.jsonl", "servers.jsonl", "stats.json"])
        get(S.STACK_REPO, S.STACK_REV, ["README.md"])
        get(S.FW_REPO, S.FW_REV, ["README.md"])
    if "stack" in what:
        get(S.STACK_REPO, S.STACK_REV, [f"stack-edu-{n:04d}.json.gz" for n in S.STACK_SHARDS.values()])
    if "work" in what:
        get_work()


if __name__ == "__main__":
    main()
