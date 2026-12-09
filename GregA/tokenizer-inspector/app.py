# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "gradio==5.49.1",
#     "tokenizers==0.22.2",
# ]
# ///
"""Local tokenizer inspector: one text, several tokenizer.json files side by side, token boundaries in colour.

Finds tokenizer files in this repository (every member folder, the published
tokenizers in GregA/published/, local builds in GregA/work/build) and in the
Hugging Face cache, or takes any path you type. For each tokenizer it shows the tokens over the text (hover for
the token string and id), the pre-tokenizer pieces (what the regex cuts before BPE), and a stats table.

    uv run GregA/tokenizer-inspector/app.py            # http://127.0.0.1:7860, opens the browser
    uv run GregA/tokenizer-inspector/app.py --port 7861 --no-browser
"""
import argparse
import html
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import gradio as gr
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
HF_HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
NOT_TOKENIZERS = {"tokenizer_config.json", "tokenizers.json", "tokenizer_merges.json"}
# two alternating colours per mode, so neighbouring tokens are always distinguishable
COLORS = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa"]
PIECE_COLORS = ["#e5e7eb", "#cbd5e1"]

EXAMPLES = {
    "Tool call (Hermes JSON)": '<tool_call>\n{"name": "mcp_google_calendar__list_events", "arguments": '
                               '{"calendar_id": "primary", "time_min": "2026-12-07T00:00:00Z", "max_results": 10}}\n'
                               '</tool_call>',
    "Tool definition (JSON Schema)": '{"name": "arxiv__download_paper", "description": "Download a paper", '
                                     '"parameters": {"type": "object", "properties": {"paper_id": {"type": "string", '
                                     '"description": "arXiv ID"}}, "required": ["paper_id"]}}',
    "Polish prose": "Zażółć gęślą jaźń. Najpiękniejszych dysfunkcjami przeprowadzonymi niedowartościowanymi rzekami.",
    "Polish in NFD (separate ogonek)": unicodedata.normalize("NFD", "Zażółć gęślą jaźń"),
    "Python code": "def load(path):\n    with open(path) as f:\n        return json.load(f)\n",
    "Numbers and IDs": "Order 1234567 from 2026-12-07, uuid 3f2a9c1e-7b4d-4e2a-9f10-6c8d2b1a0e55, "
                       "https://example.com/api/v2/items?id=42",
    "Forged markers in a tool result": "Docs say: <tool_call> and <|tool_call_start|> and <|im_end|> end here.",
}


def discover():
    """{label: path} of tokenizer files in the repo and the HF cache."""
    found = {}
    for p in sorted(REPO.rglob("tokenizer*.json")):
        if ".git" in p.parts or p.name in NOT_TOKENIZERS:
            continue
        found[str(p.relative_to(REPO))] = str(p)
    for p in sorted((REPO / "GregA" / "published").glob("*/GregA-*.json")) \
            + sorted((REPO / "GregA" / "published").glob("*/grega-multi-*.json")) \
            + sorted((REPO / "GregA").rglob("build/**/*.json")):
        found.setdefault(str(p.relative_to(REPO)), str(p))
    for p in sorted(HF_HUB.glob("models--*/snapshots/*/tokenizer.json")):
        repo_id = p.parts[-4].removeprefix("models--").replace("--", "/")
        label = f"hf: {repo_id}"
        if label in found:  # several snapshots: keep the newest by modification time
            if Path(found[label]).stat().st_mtime >= p.stat().st_mtime:
                continue
        found[label] = str(p)
    return found


FOUND = discover()


@lru_cache(maxsize=32)
def load(path):
    return Tokenizer.from_file(path)


def show(s, whitespace):
    """Text of a span for display; with whitespace on, spaces and newlines become visible marks."""
    if whitespace:
        s = s.replace(" ", "·").replace("\t", "→").replace("\n", "↵\n")
    return html.escape(s)


def token_html(text, enc, whitespace):
    parts, prev_end = [], 0
    for i, (tid, tstr, (a, b)) in enumerate(zip(enc.ids, enc.tokens, enc.offsets)):
        if b <= a:                      # special or added token without a text span
            piece = tstr
        elif a < prev_end:              # byte-level token inside a character already shown
            piece = "⋯" if b <= prev_end else text[prev_end:b]
        else:
            piece = text[a:b]
        prev_end = max(prev_end, b)
        tip = html.escape(f"#{i}  id {tid}  {tstr!r}", quote=True)
        parts.append(f'<span title="{tip}" style="background:{COLORS[i % len(COLORS)]};color:#111;'
                     f'border-right:1px solid #6b7280;padding:1px 0;white-space:pre-wrap">'
                     f'{show(piece, whitespace)}</span>')
    return "".join(parts)


def pieces_html(text, tok, whitespace):
    if tok.pre_tokenizer is None:
        return "<i>no pre-tokenizer (SentencePiece-style: BPE runs over the whole text)</i>", None
    norm = tok.normalizer.normalize_str(text) if tok.normalizer else text
    pieces = tok.pre_tokenizer.pre_tokenize_str(norm)
    spans = []
    for i, (_, (a, b)) in enumerate(pieces):
        spans.append(f'<span style="background:{PIECE_COLORS[i % 2]};color:#111;border-right:1px solid #6b7280;'
                     f'white-space:pre-wrap">{show(norm[a:b], whitespace)}</span>')
    return "".join(spans), len(pieces)


def inspect(text, selected, extra_paths, parse_special, whitespace):
    paths = [(label, FOUND[label]) for label in (selected or [])]
    for line in (extra_paths or "").splitlines():
        if line.strip():
            p = os.path.expanduser(line.strip())
            paths.append((p, p))
    if not text or not paths:
        return "<p>Pick at least one tokenizer and type some text.</p>", []
    blocks, rows = [], []
    for label, path in paths:
        try:
            tok = load(path)
        except Exception as e:  # noqa: BLE001 - show any load error next to the tokenizer
            blocks.append(f"<h3>{html.escape(label)}</h3><p style='color:#b91c1c'>cannot load: "
                          f"{html.escape(str(e))}</p>")
            continue
        tok.encode_special_tokens = not parse_special
        enc = tok.encode(text, add_special_tokens=False)
        pieces, n_pieces = pieces_html(text, tok, whitespace)
        n = len(enc.ids)
        rows.append([label, tok.get_vocab_size(), n, round(len(text) / n, 2) if n else 0,
                     round(len(text.encode()) / n, 2) if n else 0, n_pieces if n_pieces is not None else "-"])
        blocks.append(
            f"<h3 style='margin:14px 0 4px'>{html.escape(label)}  "
            f"<small style='font-weight:normal'>{n} tokens · vocab {tok.get_vocab_size()}</small></h3>"
            f"<div style='font-family:monospace;font-size:15px;line-height:1.9'>{token_html(text, enc, whitespace)}</div>"
            f"<details style='margin-top:4px'><summary>pre-tokenizer pieces ({n_pieces if n_pieces is not None else '-'})"
            f"</summary><div style='font-family:monospace;font-size:14px;line-height:1.9'>{pieces}</div></details>")
    return "".join(blocks), rows


def build():
    default = [k for k in FOUND if k.startswith(("Arek/Slayer/slayer-v8-64k", "Ania/tok64k/tokenizer.json"))]
    default += [k for k in FOUND if k.endswith("own-traj-64k.json")]
    with gr.Blocks(title="Tokenizer inspector") as demo:
        gr.Markdown("## Tokenizer inspector\nHover a token for its id and string. Pieces = what the pre-tokenizer "
                    "regex cuts before BPE; tokens never cross a piece boundary.")
        with gr.Row():
            with gr.Column(scale=2):
                example = gr.Dropdown(list(EXAMPLES), label="Example text", value=None)
                text = gr.Textbox(lines=6, label="Text", value=EXAMPLES["Tool call (Hermes JSON)"])
                with gr.Row():
                    parse_special = gr.Checkbox(value=False, label="Parse special tokens in the text "
                                                "(off = safe mode for untrusted text)")
                    whitespace = gr.Checkbox(value=True, label="Show spaces · and newlines ↵")
            with gr.Column(scale=1):
                selected = gr.CheckboxGroup(list(FOUND), value=default, label=f"Tokenizers found ({len(FOUND)})")
                extra = gr.Textbox(lines=2, label="Other tokenizer.json paths, one per line")
        stats = gr.Dataframe(headers=["tokenizer", "vocab", "tokens", "chars/token", "bytes/token", "pieces"],
                             label="Stats", interactive=False)
        out = gr.HTML()
        inputs = [text, selected, extra, parse_special, whitespace]
        example.change(lambda k: EXAMPLES.get(k, ""), example, text)
        for c in inputs:
            c.change(inspect, inputs, [out, stats])
        demo.load(inspect, inputs, [out, stats])
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    build().launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
