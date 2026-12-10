"""ChatOutEval: CPT and fertility of whole agent sessions rendered in three chat formats (the chat output a model
reads and writes at inference).

Sessions: `dataset04` of corpus v3, one row per session (copied from `data/dataset04/sessions.jsonl` of
gangel/agent-sbx-slayer-tool-calling, columns `messages` and `tools`), splits `test_ood` (four scenarios never in
training: the main result) and `test_id` (held-out sessions of scenarios whose other sessions are in `train`, so the
system prompts and tool definitions are known to our tokenizer and not to the baselines; reported next to it), read only
with --final (a measurement at the end of training; `val` for a smoke run).

Formats, rendered from local copies in `GREGA_WORK/chat_templates/` (`download.py work`; nothing is downloaded
at run time):
- `slayer`: Slayer1B ChatML with Hermes-style JSON tool blocks (`chatfmt.py`; rendered by the identical standard-library
  copy `chat_render.py`, tested equal to the dataset04 `text` column);
- `lfm2`: LFM2 ChatML with Python-style calls `[f(a='x')]` (LiquidAI/LFM2-1.2B `chat_template.jinja`);
- `lfm3`: LFM3 ChatML with XML parameters `<parameter=a>` (LiquidAI/LFM3-1.7B `chat_template.jinja`).
The Jinja templates run in a sandboxed environment with the settings of `transformers` (`trim_blocks`,
`lstrip_blocks`, its `tojson`, the `{% generation %}` tag).

Measured text: the rendered session with every special token of the format's own tokenizer removed (the final text as
at inference; markup that is plain text in that tokenizer, e.g. `<tool_call>`, stays). Tokens: that text encoded by
each tokenizer. CPT = characters / tokens; fertility = tokens / words, where words are counted once per session on the
content (system prompt, user / assistant / tool texts, tool-call arguments, tool definitions; `word_count(.., "agent")`
of the leaderboard code), so the denominator is the same for every format. Both are global over all sessions of a
split. Reasoning is never rendered (decision 13; the test sessions have none).

    code/py.sh code/chatouteval_v6.py --name NAME --final --tok c-64k=published/v6.0c/grega-multi-v6.0c-64k.json:C:native [--tok ...]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common_v6 as K  # noqa: E402
import leaderboard_v6 as L  # noqa: E402
from eval_v6 import load_tokenizers, open_tok  # noqa: E402

TEMPLATES = K.WORK / "chat_templates"
FORMATS = {  # name: (directory, template file or None for the Python renderer, tokenizer of the format)
    "slayer": ("slayer-chatml-hermes", None, "slayer-tokenizer.json"),
    "lfm2": ("lfm2-1.2B-40f3da0d", "chat_template.jinja", "tokenizer.json"),
    "lfm3": ("lfm3-1.7B-f382538c", "chat_template.jinja", "tokenizer.json"),
}
SOURCE = "dataset04"


def _args(value):
    """Tool-call arguments as a mapping (the templates refuse JSON strings)."""
    if isinstance(value, str):
        if not value.strip():
            return {}
        value = json.loads(value)
    return value if isinstance(value, dict) else {"value": value}


def _params(value):
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else None
        except json.JSONDecodeError:
            value = None
    return value or {"type": "object", "properties": {}}


def hf_tools(tools):
    """OpenAI-style tool list, as an inference server passes it to the template."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                              "parameters": _params(t.get("parameters"))}} for t in tools]


def hf_messages(messages):
    out = []
    for m in messages:
        d = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            d["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": _args(c["arguments"])}}
                               for c in m["tool_calls"]]
        out.append(d)
    return out


def session_words(messages, tools):
    """Words of the session content, the same for every format."""
    texts = [m.get("content") or "" for m in messages]
    for m in messages:
        for c in m.get("tool_calls") or []:
            texts.append(json.dumps(_args(c["arguments"]), ensure_ascii=False))
    texts += [json.dumps(t["function"], ensure_ascii=False) for t in hf_tools(tools)]
    return sum(L.word_count(t, "agent") for t in texts if t)


def _jinja_env():
    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):  # transformers' AssistantTracker without the index tracking
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

        def _render(self, caller):
            return caller()

    def raise_exception(message):
        raise ValueError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    return env


class Format:
    def __init__(self, name):
        d, tmpl, tokfile = FORMATS[name]
        self.name, self.dir = name, TEMPLATES / d
        self.tokenizer_path = self.dir / tokfile
        tj = json.loads(self.tokenizer_path.read_text(encoding="utf-8"))
        self.specials = sorted({a["content"] for a in tj["added_tokens"] if a["special"]}, key=len, reverse=True)
        self.special_re = re.compile("|".join(map(re.escape, self.specials)))
        self.template_path = self.dir / tmpl if tmpl else self.dir / "chatfmt.py"
        if tmpl:
            cfg = json.loads((self.dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.bos = cfg.get("bos_token")
            self.template = _jinja_env().from_string(self.template_path.read_text(encoding="utf-8"))
        else:
            self.template = None

    def render(self, messages, tools):
        """The full chat text (special tokens included), no generation prompt."""
        if self.template is None:
            import chat_render
            return chat_render.render(messages, tools)
        return self.template.render(messages=hf_messages(messages), tools=hf_tools(tools) or None,
                                    bos_token=self.bos, add_generation_prompt=False)

    def final_text(self, messages, tools):
        return self.special_re.sub("", self.render(messages, tools))


def sessions(corpus, split, final):
    for _, i, row in K.iter_rows(corpus, split, sources={SOURCE}, final=final):
        yield i, json.loads(row["messages"]), json.loads(row["tools"] or "[]")


def external_groups(path, key="benchmark"):
    """Group names of an external sessions file (ext_sessions_v6.py output), sorted."""
    with open(path, encoding="utf-8") as f:
        return sorted({json.loads(line)[key] for line in f})


def external_sessions(path, group, key="benchmark"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r[key] == group:
                yield r["id"], json.loads(r["messages"]), json.loads(r["tools"] or "[]")


def run(corpus, splits, final, formats, toks, stream=None):
    """{split: {"sessions", "words", formats: {fmt: {"chars", "tokens": {tok: n}}}}}. stream(split) gives the
    sessions of a split (default: dataset04 of the corpus)."""
    stream = stream or (lambda split: sessions(corpus, split, final))
    out = {}
    for split in splits:
        acc = {"sessions": 0, "words": 0, "formats": {f.name: {"chars": 0, "tokens": dict.fromkeys(toks, 0)}
                                                      for f in formats}}
        for _, messages, tools in stream(split):
            acc["sessions"] += 1
            acc["words"] += session_words(messages, tools)
            for f in formats:
                text = f.final_text(messages, tools)
                a = acc["formats"][f.name]
                a["chars"] += len(text)
                for name, tok in toks.items():
                    a["tokens"][name] += len(tok.encode(text, add_special_tokens=False).ids)
        out[split] = acc
    if len(splits) > 1:
        tot = {"sessions": sum(out[s]["sessions"] for s in splits), "words": sum(out[s]["words"] for s in splits),
               "formats": {}}
        for f in formats:
            tot["formats"][f.name] = {"chars": sum(out[s]["formats"][f.name]["chars"] for s in splits),
                                      "tokens": {n: sum(out[s]["formats"][f.name]["tokens"][n] for s in splits)
                                                 for n in toks}}
        out["all"] = tot
    for acc in out.values():
        for a in acc["formats"].values():
            a["cpt"] = {n: a["chars"] / t for n, t in a["tokens"].items()}
            a["fertility"] = {n: t / acc["words"] for n, t in a["tokens"].items()}
    return out


def report(name, res, labels, formats, source="`dataset04`"):
    names = list(labels)
    cols = list(res)
    md = [f"# ChatOutEval: {name}", "",
          f"Generated by `code/chatouteval_v6.py`. Whole {source} agent sessions rendered with each chat template, "
          "special tokens of the format's own tokenizer removed, encoded by each tokenizer. CPT = characters / tokens "
          "(higher is better), fertility = tokens / content words (lower is better; the same words for every format), "
          "both global over the sessions of a split. `test_ood` (scenarios never in training) is the main result; "
          "`test_id` holds scenarios whose other sessions are in `train` (known prompts and tool definitions, an "
          "advantage for our tokenizer over the baselines).", ""]
    md += ["| split | sessions | words | " + " | ".join(f"chars {f.name}" for f in formats) + " |",
           "|---|---:|---:|" + "---:|" * len(formats)]
    for s in cols:
        md.append(f"| {s} | {res[s]['sessions']:,} | {res[s]['words']:,} | "
                  + " | ".join(f"{res[s]['formats'][f.name]['chars']:,}" for f in formats) + " |")
    for metric, title in (("cpt", "CPT"), ("fertility", "Fertility")):
        md += ["", f"### {title}", "", "| tokenizer | " + " | ".join(f"{f.name} {s}" for f in formats for s in cols)
               + " |", "|---|" + "---:|" * (len(formats) * len(cols))]
        for n in names:
            md.append(f"| {labels[n]} | " + " | ".join(f"{res[s]['formats'][f.name][metric][n]:.3f}"
                                                        for f in formats for s in cols) + " |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok", action="append", default=[], help="candidate name=path[:regex:digits]")
    ap.add_argument("--baselines", nargs="*", default=list(K.BASELINES))
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--split", action="append", choices=K.SPLITS[1:],
                    help="default test_ood and test_id (needs --final)")
    ap.add_argument("--final", action="store_true", help="allow test_id / test_ood")
    ap.add_argument("--formats", nargs="*", default=list(FORMATS), choices=list(FORMATS))
    ap.add_argument("--sessions", help="external sessions (ext_sessions_v6.py output) instead of dataset04; "
                    "one column per benchmark plus `all`")
    args = ap.parse_args()
    stream = None
    if args.sessions:  # external sets are for the final measurement only (decided 2026-12-09)
        assert args.final, "--sessions needs --final: external sets are a final measurement, not for design choices"
        splits = external_groups(args.sessions)
        stream = lambda g: external_sessions(args.sessions, g)  # noqa: E731
    else:
        splits = args.split or ["test_ood", "test_id"]
        for s in splits:
            K.check_split_access(s, args.final)
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(args.name, "chatouteval_v6.py", vars(args), corpus)
    toks, labels = {}, {}
    for key, label, path, _ in load_tokenizers(args.tok, args.baselines):
        log.tokenizer(key, path)
        toks[key], labels[key] = open_tok(path), label
    formats = [Format(f) for f in args.formats]
    log.data["formats"] = {f.name: {"template": str(f.template_path), "template_sha256": K.sha256(f.template_path),
                                    "format_tokenizer_sha256": K.sha256(f.tokenizer_path),
                                    "specials_removed": len(f.specials)} for f in formats}
    if args.sessions:
        log.data["sessions_file"] = {"path": args.sessions, "sha256": K.sha256(Path(args.sessions))}
    res = run(corpus, splits, args.final, formats, toks, stream)
    out = K.RESULTS / "chatouteval" / args.name
    out.mkdir(parents=True, exist_ok=True)
    src = f"external (`{Path(args.sessions).parent.name}`, one column per benchmark)" if args.sessions else "`dataset04`"
    (out / "RESULTS.md").write_text(report(args.name, res, labels, formats, src), encoding="utf-8")
    log.write(out / "results.json", results=res, labels=labels)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
