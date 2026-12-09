"""pomiar_trajektorii.py — our tokenizers on the agent-trajectory sessions of gangel/agent-sbx-slayer-tool-calling.

Sessions: data/dataset04/sessions.jsonl (pinned revision), splits test_id and test_ood. Each session is rendered as
text with the Slayer1B chat formatter (chatfmt.py turns: '<|im_start|>role\\n' + text + '<|im_end|>\\n'), then the 9
chat markers are removed, as in the POC ("chat markers are stripped before counting"). Metric: characters per token
(higher is better), no BOS. Control: Slayer1B 1.12 tokenizer (0640d3bd) must reproduce the POC's 2.89 (test_ood) and
3.08 (test_id). Usage: python pomiar_trajektorii.py name=tokenizer.json ...
"""
import importlib.util
import json
import sys
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download
from tokenizers import Tokenizer

REPO, REV = "gangel/agent-sbx-slayer-tool-calling", "8348fd1c"
MARKERS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<tool_response>",
           "</tool_response>", "<tools>", "</tools>"]


def load_fmt():
    # the Slayer1B chat formatter that rendered the dataset (dataset README: chatfmt.py of Slayer1B-1.10-Instruct-30.11)
    path = hf_hub_download("SlayerLab/Slayer1B-1.10-Instruct-30.11", "chatfmt.py")
    spec = importlib.util.spec_from_file_location("chatfmt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Fmt


def render(Fmt, messages, tools):
    turns = Fmt.turns(Fmt, messages, tools or [])  # turns() only calls static helpers, no tokenizer needed
    return "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text, _ in turns)


def strip(text):
    for m in MARKERS:
        text = text.replace(m, "")
    return text


def main():
    Fmt = load_fmt()
    texts = {"test_id": [], "test_ood": []}
    with HfFileSystem().open(f"datasets/{REPO}@{REV}/data/dataset04/sessions.jsonl", "rb") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] in texts:
                texts[r["split"]].append(strip(render(Fmt, r["messages"], r["tools"])))
    print({k: (len(v), sum(map(len, v))) for k, v in texts.items()})
    print(f"{'tokenizer':12s} {'test_id':>8s} {'test_ood':>8s}")
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        tk = Tokenizer.from_file(path)
        row = []
        for split in ("test_id", "test_ood"):
            chars = sum(map(len, texts[split]))
            toks = sum(len(tk.encode(t, add_special_tokens=False).ids) for t in texts[split])
            row.append(chars / toks)
        print(f"{name:12s} {row[0]:8.2f} {row[1]:8.2f}")


if __name__ == "__main__":
    main()
