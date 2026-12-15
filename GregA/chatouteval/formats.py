"""Chat formats of ChatOutEval: how a session is rendered, and which special tokens are removed from it.

The formats live in `templates/<name>/`, copied unchanged from a Hugging Face model repo at a pinned revision:
the template (`chat_template.jinja`, or `chatfmt.py` for Slayer), the licence, and `format.json` with the source,
the SHA-256 of each upstream file, the BOS token and the special tokens of the format's own tokenizer (taken from its
`tokenizer.json`). A measurement reads only these files; `verify()` (run by `chatouteval.py prepare`) downloads the
upstream files and checks that the committed ones still equal them.

- `slayer`: Slayer1B ChatML with Hermes-style JSON tool blocks (`chatfmt.py` of SlayerLab/Slayer1B-1.10-Instruct-30.11,
  Apache-2.0). `chatfmt.py` renders straight to token ids, so `render_slayer` below gives the same turns as text
  (test_chatouteval.py checks the turns against `chatfmt.Fmt.turns`);
- `lfm2`: LFM2 ChatML with Python-style calls `[f(a='x')]` (LiquidAI/LFM2-1.2B `chat_template.jinja`, LFM Open License);
- `lfm3`: LFM3 ChatML with XML parameters `<parameter=a>` (LiquidAI/LFM3-1.7B `chat_template.jinja`, LFM Open License).

The Jinja templates run in a sandboxed environment with the settings of `transformers` (`trim_blocks`,
`lstrip_blocks`, its `tojson`, the `{% generation %}` tag); on the 23 `val` sessions of dataset04 this gave the text
of `transformers` 4.57.1 `apply_chat_template` exactly.

Measured text (`Format.final_text`): the rendered session with every special token of the format's own tokenizer
removed, i.e. the text a model of that family reads and writes at inference; markup that is plain text in that
tokenizer (e.g. `<tool_call>` for Slayer) stays. Reasoning is never rendered.
"""
import hashlib
import json
import re
import time
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent / "templates"
# name: (repo, revision, template file or None for render_slayer, {upstream file: sha256}); the template file and the
# files listed in COPIED are stored unchanged in templates/<name>/
FORMATS = {
    "slayer": ("SlayerLab/Slayer1B-1.10-Instruct-30.11", "53d5fc64c7ef304c458d45a697c5287c939d22b6", None, {
        "chatfmt.py": "cdde2be3bcc7e87ac529395dac914ffeb5d1f1b8ec6aaeede824e28751919ef2",
        "tokenizer.json": "0640d3bd3674d7a6e59c540d945a2ad275a12e1bcaeb6007c37a90751f9815dd",
    }),
    "lfm2": ("LiquidAI/LFM2-1.2B", "40f3da0d0164913923aee9462c23077868b816a3", "chat_template.jinja", {
        "LICENSE": "61d7e939a05911c765b7e98ffaa1ab5ca6c0174a65350766c25cb10197d19fc8",
        "chat_template.jinja": "5504d163d879bfb6fd4135b7fa3d56768b2e69dd718338f7b146750289f46ab0",
        "tokenizer.json": "98cff83b4f6d7e9d8929bebc62b07e92cf1b3f99c80d16bafe8b84a75448f40b",
        "tokenizer_config.json": "63ced8ee8627fa4b0638c4c057351f00fb4e332ca2327a9a00eecc5978e84835",
    }),
    "lfm3": ("LiquidAI/LFM3-1.7B", "f382538cba9c99c6706a608e91c567c7b530b751", "chat_template.jinja", {
        "LICENSE": "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c",
        "chat_template.jinja": "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818",
        "tokenizer.json": "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701",
        "tokenizer_config.json": "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457",
    }),
}
COPIED = ("chatfmt.py", "chat_template.jinja", "LICENSE")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    """{file: local path} of a format's pinned upstream files (Hugging Face cache), checked against their SHA-256."""
    from huggingface_hub import hf_hub_download
    repo, rev, _, files = FORMATS[name]
    out = {}
    for f, digest in files.items():
        path = hf_hub_download(repo, f, revision=rev)
        got = sha256(path)
        assert got == digest, f"{repo}@{rev[:8]} {f}: sha256 {got} != pinned {digest}"
        out[f] = path
    return out


def format_json(name, files):
    """The `format.json` of a format, from its upstream files {file: path}."""
    repo, rev, tmpl, pins = FORMATS[name]
    tj = json.loads(Path(files["tokenizer.json"]).read_text(encoding="utf-8"))
    bos = None
    if "tokenizer_config.json" in files:
        bos = json.loads(Path(files["tokenizer_config.json"]).read_text(encoding="utf-8")).get("bos_token")
    return {"name": name, "repo": repo, "revision": rev, "template": tmpl or "chatfmt.py (rendered by render_slayer)",
            "upstream_sha256": pins, "bos_token": bos,
            "special_tokens": sorted(a["content"] for a in tj["added_tokens"] if a["special"])}


def write_templates(name):
    """(Re)write templates/<name>/ from the pinned upstream files."""
    import shutil
    files = fetch(name)
    d = TEMPLATES / name
    d.mkdir(parents=True, exist_ok=True)
    for f in COPIED:
        if f in files:
            shutil.copyfile(files[f], d / f)
    (d / "format.json").write_text(json.dumps(format_json(name, files), indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")


def verify(name):
    """Check templates/<name>/ against the pinned upstream files (downloads them)."""
    files = fetch(name)
    d = TEMPLATES / name
    for f in COPIED:
        if f in files:
            assert sha256(d / f) == FORMATS[name][3][f], f"{d / f}: not the upstream file"
    got = json.loads((d / "format.json").read_text(encoding="utf-8"))
    assert got == format_json(name, files), f"{d / 'format.json'}: differs from the upstream files"


# --- slayer: standard-library copy of chatfmt.Fmt.render (the formatter of gangel/agent-sbx-slayer-tool-calling) ---

TOOLS_HEADER = "# Tools\n\nYou can call functions to help with the user's request. Available functions:\n<tools>\n"
TOOLS_FOOTER = ("</tools>\n\nTo call a function, reply with one or more blocks:\n<tool_call>\n"
                "{\"name\": \"<function name>\", \"arguments\": {<arguments as JSON>}}\n</tool_call>\n"
                "Function results come back in a tool message inside <tool_response></tool_response>. "
                "Use them to answer the user.")


def _json(value):
    if isinstance(value, str):
        try:
            return json.loads(value) if value.strip() else {}
        except json.JSONDecodeError:
            return None
    return value


def _tools_block(tools):
    lines = [json.dumps({"name": t["name"], "description": t.get("description") or "",
                         "parameters": _json(t.get("parameters")) or {"type": "object", "properties": {}}},
                        ensure_ascii=False) for t in tools]
    return TOOLS_HEADER + "\n".join(lines) + "\n" + TOOLS_FOOTER


def _call_text(calls):
    return "\n".join("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": _json(c["arguments"])},
                                                  ensure_ascii=False) + "\n</tool_call>" for c in calls)


def _slayer_turns(messages, tools):
    """(role, text) turns: system and developer messages joined into one system turn with the tool block,
    consecutive tool messages merged into one tool turn."""
    out = []
    sys_txt = "\n\n".join((m["content"] or "").strip() for m in messages
                          if m["role"] in ("system", "developer") and (m["content"] or "").strip())
    if tools:
        sys_txt = (sys_txt + "\n\n" if sys_txt else "") + _tools_block(tools)
    if sys_txt:
        out.append(("system", sys_txt))
    for m in messages:
        role = m["role"]
        if role in ("system", "developer"):
            continue
        if role == "assistant":
            parts = [m["content"].strip()] if (m.get("content") or "").strip() else []
            if m.get("tool_calls"):
                parts.append(_call_text(m["tool_calls"]))
            out.append(("assistant", "\n".join(parts)))
        elif role == "tool":
            block = "<tool_response>\n" + (m.get("content") or "") + "\n</tool_response>"
            if out and out[-1][0] == "tool":
                out[-1] = ("tool", out[-1][1] + "\n" + block)
            else:
                out.append(("tool", block))
        else:
            out.append(("user", m.get("content") or ""))
    return out


def render_slayer(messages, tools):
    return "<|endoftext|>" + "".join(f"<|im_start|>{r}\n{t}<|im_end|>\n" for r, t in _slayer_turns(messages, tools))


# --- Jinja templates (LFM2, LFM3) ---

def arguments(value):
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
            d["tool_calls"] = [{"type": "function",
                                "function": {"name": c["name"], "arguments": arguments(c["arguments"])}}
                               for c in m["tool_calls"]]
        out.append(d)
    return out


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
    """A chat format: `render` gives the full chat text, `final_text` the measured text (specials removed)."""

    def __init__(self, name):
        d = TEMPLATES / name
        self.name = name
        self.spec = json.loads((d / "format.json").read_text(encoding="utf-8"))
        self.specials = sorted(self.spec["special_tokens"], key=len, reverse=True)
        self.special_re = re.compile("|".join(map(re.escape, self.specials)))
        self.bos = self.spec["bos_token"]
        tmpl = FORMATS[name][2]
        self.template = _jinja_env().from_string((d / tmpl).read_text(encoding="utf-8")) if tmpl else None
        self.meta = {k: self.spec[k] for k in ("repo", "revision", "template", "upstream_sha256")}
        self.meta["specials_removed"] = len(self.specials)

    def render(self, messages, tools):
        """The full chat text (special tokens included), no generation prompt."""
        if self.template is None:
            return render_slayer(messages, tools)
        return self.template.render(messages=hf_messages(messages), tools=hf_tools(tools) or None,
                                    bos_token=self.bos, add_generation_prompt=False)

    def final_text(self, messages, tools):
        return self.special_re.sub("", self.render(messages, tools))
