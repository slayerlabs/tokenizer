"""Tests of ChatOutEval: session conversion, each format's markup, special-token removal, counting and scores.

    uv run pytest -q
`needs_download` tests download the upstream chat-format files and NLTK data and are skipped offline.
"""
import json

import pytest

import chatouteval as C
import formats as F
import leaderboard as L
import sessions as S
import toksource as T
import words as W

MESSAGES = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "Pogoda w Krakowie?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"name": "get_weather", "arguments": json.dumps({"city": "Kraków", "note": "a\nb \"q\""})}]},
    {"role": "tool", "content": '{"temp_c": 3}'},
    {"role": "assistant", "content": "W Krakowie jest 3°C."},
]
TOOLS = [{"name": "get_weather", "description": "Weather <now> & later",
          "parameters": json.dumps({"type": "object", "properties": {"city": {"type": "string"}}})}]


# --- formats ---

def test_slayer_hermes_json_needs_nothing():
    full = F.render_slayer(MESSAGES, TOOLS)
    assert full.startswith("<|endoftext|><|im_start|>system\nYou are an agent.\n\n# Tools\n")
    assert '{"name": "get_weather", "arguments": {"city": "Kraków", "note": "a\\nb \\"q\\""}}' in full
    assert "<|im_start|>tool\n<tool_response>\n{\"temp_c\": 3}\n</tool_response><|im_end|>" in full


def test_slayer_turns_equal_chatfmt():
    """render_slayer gives the turns of the committed upstream chatfmt.py (which renders to token ids)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("chatfmt", F.TEMPLATES / "slayer" / "chatfmt.py")
    chatfmt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chatfmt)
    fmt = chatfmt.Fmt.__new__(chatfmt.Fmt)  # turns() needs no tokenizer
    many = [*MESSAGES[:3], {"role": "tool", "content": "a"}, {"role": "tool", "content": "b"}, MESSAGES[4]]
    for msgs, tools in ((MESSAGES, TOOLS), (MESSAGES, []), (many, TOOLS)):
        assert F._slayer_turns(msgs, tools) == [(r, t) for r, t, _ in fmt.turns(msgs, tools)]


def test_slayer_specials_removed():
    f = F.Format("slayer")
    text = f.final_text(MESSAGES, TOOLS)
    assert "<|im_start|>" not in text and "<|endoftext|>" not in text
    assert "<tool_call>" in text and "<tool_response>" in text  # plain text in the Slayer tokenizer


def test_lfm2_python_calls():
    f = F.Format("lfm2")
    full = f.render(MESSAGES, TOOLS)
    assert full.startswith("<|startoftext|><|im_start|>system\nYou are an agent.\nList of tools: <|tool_list_start|>[")
    assert "<|tool_call_start|>[get_weather(city='Kraków', note='a\\nb \"q\"')]<|tool_call_end|>" in full
    assert "Weather <now> & later" in full  # tojson without HTML escaping, non-ASCII kept
    text = f.final_text(MESSAGES, TOOLS)
    assert "<|" not in text and "[get_weather(city='Kraków'" in text


def test_lfm3_xml_parameters():
    f = F.Format("lfm3")
    full = f.render(MESSAGES, TOOLS)
    assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nKraków\n</parameter>\n" in full
    assert "<parameter=note>\na\nb \"q\"\n</parameter>" in full  # raw value, no escaping
    assert "<tool_response>\n{\"temp_c\": 3}\n</tool_response>" in full
    text = f.final_text(MESSAGES, TOOLS)
    assert "<|im_start|>" not in text and "<tool_call>" in text and "<think></think>" in text


@pytest.mark.needs_download
@pytest.mark.parametrize("name", list(F.FORMATS))
def test_templates_equal_upstream(name):
    try:
        F.fetch(name)
    except Exception as e:  # offline or the Hub unreachable
        pytest.skip(f"Hub not reachable: {e}")
    F.verify(name)


@pytest.mark.needs_download
def test_words_count_json_and_prose(tmp_path):
    try:
        W.setup(C.CACHE)
    except Exception as e:
        pytest.skip(f"NLTK punkt_tab not available: {e}")
    assert W.word_count("Pogoda w Krakowie?") == 4
    assert W.word_count('{"temp_c": 3}') == 5  # {, "temp_c", :, 3, } as lexer tokens; whitespace dropped
    assert W.session_words(MESSAGES, TOOLS) > 10


# --- session conversion ---

def test_exgentic_conversion():
    system = [{"type": "text", "content": "Be brief."}]
    msgs = [{"role": "user", "parts": [{"type": "text", "content": "list files"}]},
            {"role": "assistant", "parts": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "tool_call", "id": "1", "name": "ls", "arguments": {"path": "/"}}]},
            {"role": "user", "parts": [{"type": "tool_call_response", "id": "1",
                                        "result": json.dumps([{"type": "text", "text": "bin\netc"}])}]},
            {"role": "tool", "parts": [{"type": "tool_call_response", "id": "2", "result": "{\"ok\": true}"}]},
            {"role": "developer", "parts": [{"type": "text", "content": "rule"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "done"}]}]
    out = S.convert_messages(system, msgs)
    assert out == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "list files"},
                   {"role": "assistant", "content": "", "tool_calls": [{"name": "ls", "arguments": '{"path": "/"}'}]},
                   {"role": "tool", "content": "bin\netc"}, {"role": "tool", "content": '{"ok": true}'},
                   {"role": "system", "content": "rule"}, {"role": "assistant", "content": "done"}]
    assert S.convert_tools([{"type": "function", "name": "ls", "description": "d"}]) == [
        {"name": "ls", "description": "d", "parameters": {"type": "object", "properties": {}}}]


def test_toolathlon_conversion():
    row = {"config": json.dumps({"system_prompts": {"agent": "Workspace: /w"}}),
           "messages": json.dumps([
               {"role": "user", "content": "plan a trip"},
               {"role": "assistant", "content": "ok", "tool_calls": str([{"id": "t1", "type": "function", "function":
                                                                         {"name": "date", "arguments": ""}}])},
               {"role": "tool", "content": '{"type":"text","text":"2025-10-18","annotations":null}',
                "tool_call_id": "t1"}]),
           "tool_calls": json.dumps({"tools": [{"type": "function", "function": {
               "name": "date", "description": "d", "parameters": {"type": "object"}}}]})}
    msgs, tools = S.toolathlon_session(row)
    assert msgs == [{"role": "system", "content": "Workspace: /w"}, {"role": "user", "content": "plan a trip"},
                    {"role": "assistant", "content": "ok", "tool_calls": [{"name": "date", "arguments": "{}"}]},
                    {"role": "tool", "content": "2025-10-18"}]
    assert tools == [{"name": "date", "description": "d", "parameters": {"type": "object"}}]


# --- counting and scores, offline: a word-level tokenizer and two stand-in formats ---

class Plain:
    """A stand-in format: a line `TOOL <name>` per tool, then the contents joined by newlines; `loud` adds a fixed
    header word."""

    def __init__(self, name, extra=""):
        self.name, self.extra = name, extra

    def final_text(self, messages, tools):
        return self.extra + "".join(f"TOOL {t['name']}\n" for t in tools) + "\n".join(m.get("content") or ""
                                                                                    for m in messages)


def _word_tokenizer():
    """Lossy: every word becomes [UNK]."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.encode_special_tokens = True
    return tok


def _byte_tokenizer():
    """Lossless: byte-level, no merges, one token per UTF-8 byte."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.encode_special_tokens = True
    return tok


def _set(tmp_path, name, sessions):
    """A prepared set: sessions [(group, [content], optional [tool name])], 10 words each."""
    d = tmp_path / name
    d.mkdir()
    rows, words = [], {}
    for i, (group, contents, *tools) in enumerate(sessions):
        msgs = [{"role": "user", "content": c} for c in contents]
        defs = [{"name": t, "description": "", "parameters": {}} for t in (tools[0] if tools else [])]
        rows.append(json.dumps({"id": f"{name}/{i}", "benchmark": group, "harness": "h",
                                "messages": json.dumps(msgs), "tools": json.dumps(defs)}))
        words[f"{name}/{i}"] = 10
    (d / "sessions.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
    (d / "meta.json").write_text("{}", encoding="utf-8")
    return d


def _quiet(*_):
    pass


def test_evaluate_one_result_per_format(tmp_path):
    sets = {"a": _set(tmp_path, "a", [("a", ["ab cd"]), ("a", ["ef"])]),
            "b": _set(tmp_path, "b", [("x", ["żółw"]), ("y", ["g h i j"])])}
    m = C.evaluate({"w": _word_tokenizer()}, sets, [Plain("plain"), Plain("loud", "HDR ")], log=_quiet)
    assert m["a"]["formats"]["plain"]["tokens"]["w"] == [2, 1]  # per session
    counts = C.group_counts(m)
    a = counts["a"]["a"]
    assert a["sessions"] == 2 and a["words"] == 20
    assert a["formats"]["plain"] == {"chars": 7, "bytes": 7, "tools_bytes": 0, "tokens": {"w": 3},
                                     "tools_tokens": {"w": 0}, "lossy": {"w": 2}}
    assert a["formats"]["loud"]["tokens"] == {"w": 5} and a["formats"]["loud"]["chars"] == 15
    assert counts["b"]["x"]["formats"]["plain"] == {"chars": 4, "bytes": 7, "tools_bytes": 0, "tokens": {"w": 1},
                                                    "tools_tokens": {"w": 0}, "lossy": {"w": 1}}
    sc = C.scores(counts)["w"]
    assert set(sc) == {"plain", "loud"}  # one result per format
    # set a: 7 / 3; set b: (4 + 7) / (1 + 4); the format's value: the sums over both sets, each set weighing as
    # much as its text
    assert sc["plain"]["sets"]["a"]["cpt"] == pytest.approx(7 / 3)
    assert sc["plain"]["sets"]["b"]["cpt"] == pytest.approx(11 / 5)
    assert sc["plain"]["cpt"] == pytest.approx((7 + 11) / (3 + 5))
    assert sc["plain"]["fertility"] == pytest.approx((3 + 5) / (20 + 20))
    assert sc["plain"]["sets"]["b"]["bpt"] == pytest.approx((7 + 7) / 5)
    assert sc["plain"]["sets"]["b"]["groups"]["x"]["fertility"] == pytest.approx(1 / 10)
    assert sc["loud"]["sets"]["a"]["cpt"] == pytest.approx(15 / 5)
    assert sc["plain"]["lossy_sessions"] == 4
    assert sc["plain"]["score"] is None and sc["plain"]["tools_bpt"] is None  # no tool definitions in these sets
    mn = C.means(C.scores(counts))["w"]  # next to the formats: their plain mean
    assert mn["cpt"] == pytest.approx((sc["plain"]["cpt"] + sc["loud"]["cpt"]) / 2)
    assert mn["sets"]["a"]["fertility"] == pytest.approx((3 / 20 + 5 / 20) / 2)


def test_score_weights_tool_definitions_and_the_rest(tmp_path):
    # with tools: "TOOL get\nab cd" = 14 bytes, 4 word tokens; without: "ab cd" = 5 bytes, 2 tokens
    sets = {"a": _set(tmp_path, "a", [("g", ["ab cd"], ["get"]), ("h", ["ef"])]),
            "b": _set(tmp_path, "b", [("b", ["ghi jk lm"], ["x", "y"])])}
    counts = C.group_counts(C.evaluate({"w": _word_tokenizer()}, sets, [Plain("plain")], log=_quiet))
    g = counts["a"]["g"]["formats"]["plain"]
    assert (g["bytes"], g["tools_bytes"], g["tokens"]["w"], g["tools_tokens"]["w"]) == (14, 9, 4, 2)
    sc = C.scores(counts)["w"]["plain"]
    assert sc["sets"]["a"]["groups"]["g"]["tools_bpt"] == pytest.approx(9 / 2)
    assert sc["sets"]["a"]["groups"]["g"]["rest_bpt"] == pytest.approx(5 / 2)
    assert sc["sets"]["a"]["groups"]["g"]["score"] == pytest.approx(1 / (0.4 / 4.5 + 0.6 / 2.5))
    assert sc["sets"]["a"]["groups"]["h"]["score"] is None  # a group without tool definitions has no score
    # all sets: each part pooled over every session (tools: 9 + 14 bytes, 2 + 4 tokens; rest: 5 + 2 + 9 bytes,
    # 2 + 1 + 3 tokens), then the parts combined with the fixed weights
    tools, rest = (9 + 14) / (2 + 4), (5 + 2 + 9) / (2 + 1 + 3)
    assert sc["tools_bpt"] == pytest.approx(tools) and sc["rest_bpt"] == pytest.approx(rest)
    assert sc["score"] == pytest.approx(1 / (C.TOOLS_WEIGHT / tools + (1 - C.TOOLS_WEIGHT) / rest))
    assert sc["bpt"] == pytest.approx((14 + 2 + 23) / (4 + 1 + 7))  # the whole session, parts not weighted


def test_lossless_tokenizer_passes_the_check(tmp_path):
    sets = {"a": _set(tmp_path, "a", [("a", ["Zażółć gęślą jaźń <|im_end|>"]), ("a", ["{\"k\": [1, 2]}\n\tx"])])}
    _, sc, _, lossy = C.measure({"b": _byte_tokenizer(), "w": _word_tokenizer()}, sets, [Plain("plain")], log=_quiet)
    assert sc["b"]["plain"]["bpt"] == 1.0 and sc["b"]["plain"]["lossy_sessions"] == 0  # one token per byte
    assert lossy["b"] == {"plain": {}} and lossy["w"] == {"plain": {"a": ["a/0", "a/1"]}}
    assert "| w | plain | 2 (`a/0`) |" in C.lossless_lines(sc, lossy)


def test_bootstrap_ci(tmp_path):
    sets = {"a": _set(tmp_path, "a", [("a", ["ab cd"], ["t"]), ("a", ["ef gh ij"], ["t", "u"]), ("a", ["k"], ["v"])]),
            "b": _set(tmp_path, "b", [("b", ["same"]), ("b", ["same"])])}
    toks, fmts = {"w": _word_tokenizer()}, [Plain("plain"), Plain("loud", "HDR ")]
    _, sc, mn, _ = C.measure(toks, sets, fmts, log=_quiet)
    _, sc2, _, _ = C.measure(toks, sets, fmts, log=_quiet)
    w = sc["w"]["plain"]
    assert w["sets"]["b"]["ci"]["cpt"] == [4.0, 4.0]  # identical sessions: no spread
    lo, hi = w["ci"]["cpt"]
    assert lo < w["cpt"] < hi and lo < hi
    assert sc2["w"]["plain"]["ci"] == w["ci"]  # fixed seed: the same interval every run
    lo, hi = mn["w"]["ci"]["bpt"]
    assert lo <= mn["w"]["bpt"] <= hi
    lo, hi = mn["w"]["ci"]["score"]  # the ChatOutEval value
    assert lo <= mn["w"]["score"] <= hi
    assert w["sets"]["b"]["ci"]["score"] is None  # set b has no tool definitions


def test_leaderboard_export(tmp_path):
    sets = {"a": _set(tmp_path, "a", [("a", ["ab cd"], ["t"]), ("a", ["ef"], ["u"])])}
    _, sc, mn, _ = C.measure({"b": _byte_tokenizer(), "w": _word_tokenizer()}, sets,
                             [Plain("slayer"), Plain("lfm2", "X ")], log=_quiet)
    out = L.export(sc, mn, {"git_commit": "abc", "name": "t", "tools_weight": 0.4})
    assert out["spec_version"] == "v0.4"
    assert [d["key"] for d in out["datasets"]] == ["chatouteval"]  # one benchmark: the ChatOutEval value
    assert out["datasets"][0]["name"] == "ChatOutEval · agent sessions (Slayer, LFM2)"
    assert out["datasets"][0]["revision"] == "abc" and out["datasets"][0]["text"] is True
    assert out["benchmark_sets"] == {"chatouteval": ["chatouteval"]}
    assert out["generated_by"]["tools_weight"] == 0.4
    assert out["cells"]["chatouteval"]["b"] == {"value": 1.0, "ci": [1.0, 1.0], "status": None, "overlap": False}
    w = out["cells"]["chatouteval"]["w"]
    assert w["value"] == pytest.approx(mn["w"]["score"]) and w["status"] == "lossy"
    json.dumps(out)  # serialisable as is


def test_limit_per_group(tmp_path):
    sets = {"a": _set(tmp_path, "a", [("g", ["x"]), ("g", ["y"]), ("h", ["z"])])}
    counts = C.group_counts(C.evaluate({"w": _word_tokenizer()}, sets, [Plain("plain")], limit=1, log=_quiet))
    assert {g: c["sessions"] for g, c in counts["a"].items()} == {"g": 1, "h": 1}


def test_report_has_a_column_per_format(tmp_path):
    sets = {"a": _set(tmp_path, "a", [("g", ["ab cd"], ["t"]), ("h", ["ef"])])}
    counts, sc, mn, lossy = C.measure({"w1": _word_tokenizer(), "w2": _byte_tokenizer()}, sets,
                                      [Plain("plain"), Plain("loud", "X ")], log=_quiet)
    md = C.report("t", counts, sc, mn, lossy, {})
    assert "| tokenizer | ChatOutEval | plain | loud |" in md
    assert "| tokenizer | plain | loud | mean of formats |" in md
    assert "| tokenizer | all sets | a | a/g | a/h |" in md
    assert "### BPT of the tool definitions (higher is better)" in md
    assert "| a | h | 1 | 10 | 2 | 4 | 0.0% | 0.0% |" in md  # sessions table: no tool definitions in group h
    assert "## Format `loud`" in md and "## 95% confidence intervals" in md and "## Lossless check" in md
    assert mn["w1"]["score"] > mn["w2"]["score"]  # a whole word as one [UNK] beats one token per byte
    assert md.index("| w1 |") < md.index("| w2 |")  # tokenizers by ChatOutEval, best first


# --- tokenizer sources ---

def test_load_tokenizer_from_file_and_dir(tmp_path):
    tok = _byte_tokenizer()
    tok.enable_truncation(4)  # stored in the file, as in some model repos
    tok.enable_padding(length=8)
    tok.save(str(tmp_path / "tokenizer.json"))
    for src in (tmp_path / "tokenizer.json", tmp_path):
        t, prov = T.load(str(src), tmp_path)
        assert t.encode_special_tokens and prov["sha256"] == F.sha256(tmp_path / "tokenizer.json")
        assert prov["vocab_size"] == 256
        assert len(t.encode("abcdef", add_special_tokens=False).ids) == 6  # neither cut nor padded


def test_source_syntax():
    assert T.parse_hub("SlayerLab/slayer-tokenizer-v9.1-64k") == ("model", "SlayerLab/slayer-tokenizer-v9.1-64k",
                                                                   None, None)
    assert T.parse_hub("dataset:SlayerLab/tokenizers@2cef0e19:GollemTokenizer/49152/tokenizer.json") == (
        "dataset", "SlayerLab/tokenizers", "2cef0e19", "GollemTokenizer/49152/tokenizer.json")
    assert T.parse_hub("https://example.com/x") is None
    assert T.raw_url("https://github.com/slayerlabs/tokenizer/blob/6761e89/Aleksander%20O/pOnczek/t.json") == (
        "https://raw.githubusercontent.com/slayerlabs/tokenizer/6761e89/Aleksander%20O/pOnczek/t.json")


def test_leaderboard_sources(tmp_path):
    data = {"tokenizers": [
        {"id": "m", "repo": "o/m", "repo_type": "model", "revision": "r1", "measured_revision": "r2"},
        {"id": "tokenizers:x", "repo": "o/d", "repo_type": "dataset", "revision": "r3"},
        {"id": "g", "repo": "github.com/o/r", "repo_type": "github", "revision": "c",
         "source_url": "https://github.com/o/r/blob/main/a%20b/tokenizer.json"},
        {"id": "s", "repo": "o/s", "repo_type": "space", "revision": "r4"}]}
    p = tmp_path / "leaderboard.json"
    p.write_text(json.dumps(data))
    sources, skipped = T.leaderboard_sources(p)
    # every row at its pinned revision, a GitHub row too, whatever ref its source_url names
    assert sources == {"m": "model:o/m@r2", "tokenizers:x": "dataset:o/d@r3",
                       "g": "https://github.com/o/r/blob/c/a%20b/tokenizer.json"}
    assert skipped == {"s": "repo_type 'space' is not supported"}  # reported, not fatal
    assert T.leaderboard_sources(p, ["g"]) == ({"g": "https://github.com/o/r/blob/c/a%20b/tokenizer.json"}, {})
    with pytest.raises(ValueError, match="nope"):
        T.leaderboard_sources(p, ["nope"])


def test_prepared_sets_missing(tmp_path):
    with pytest.raises(SystemExit, match="prepare --sets exgentic"):
        C.prepared_sets(tmp_path, ["exgentic"])
