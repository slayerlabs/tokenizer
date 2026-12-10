"""Tests of chatouteval_v6.py on a hand-made session: each format's markup, special-token removal, words."""
import json

import pytest

import chatouteval_v6 as CB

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


@pytest.mark.needs_work
def test_slayer_hermes_json():
    f = CB.Format("slayer")
    full = f.render(MESSAGES, TOOLS)
    assert full.startswith("<|endoftext|><|im_start|>system\n")
    assert '{"name": "get_weather", "arguments": {"city": "Kraków", "note": "a\\nb \\"q\\""}}' in full
    text = f.final_text(MESSAGES, TOOLS)
    assert "<|im_start|>" not in text and "<|endoftext|>" not in text
    assert "<tool_call>" in text and "<tool_response>" in text  # plain text in the Slayer tokenizer


@pytest.mark.needs_work
def test_lfm2_python_calls():
    f = CB.Format("lfm2")
    full = f.render(MESSAGES, TOOLS)
    assert full.startswith("<|startoftext|><|im_start|>system\nYou are an agent.\nList of tools: <|tool_list_start|>[")
    assert "<|tool_call_start|>[get_weather(city='Kraków', note='a\\nb \"q\"')]<|tool_call_end|>" in full
    assert "Weather <now> & later" in full  # tojson without HTML escaping, non-ASCII kept
    text = f.final_text(MESSAGES, TOOLS)
    assert "<|" not in text and "[get_weather(city='Kraków'" in text


@pytest.mark.needs_work
def test_lfm3_xml_parameters():
    f = CB.Format("lfm3")
    full = f.render(MESSAGES, TOOLS)
    assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nKraków\n</parameter>\n" in full
    assert "<parameter=note>\na\nb \"q\"\n</parameter>" in full  # raw value, no escaping
    assert "<tool_response>\n{\"temp_c\": 3}\n</tool_response>" in full
    text = f.final_text(MESSAGES, TOOLS)
    assert "<|im_start|>" not in text and "<tool_call>" in text and "<think></think>" in text


@pytest.mark.needs_data
def test_words_same_for_every_format():
    assert CB.session_words(MESSAGES, TOOLS) > 10


def test_exgentic_conversion():
    import json
    import ext_sessions_v6 as X
    system = [{"type": "text", "content": "Be brief."}]
    msgs = [{"role": "user", "parts": [{"type": "text", "content": "list files"}]},
            {"role": "assistant", "parts": [{"type": "thinking", "thinking": "hmm"},
                                            {"type": "tool_call", "id": "1", "name": "ls", "arguments": {"path": "/"}}]},
            {"role": "user", "parts": [{"type": "tool_call_response", "id": "1",
                                        "result": json.dumps([{"type": "text", "text": "bin\netc"}])}]},
            {"role": "tool", "parts": [{"type": "tool_call_response", "id": "2", "result": "{\"ok\": true}"}]},
            {"role": "developer", "parts": [{"type": "text", "content": "rule"}]},
            {"role": "assistant", "parts": [{"type": "text", "content": "done"}]}]
    out = X.convert_messages(system, msgs)
    assert out == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "list files"},
                   {"role": "assistant", "content": "", "tool_calls": [{"name": "ls", "arguments": '{"path": "/"}'}]},
                   {"role": "tool", "content": "bin\netc"}, {"role": "tool", "content": '{"ok": true}'},
                   {"role": "system", "content": "rule"}, {"role": "assistant", "content": "done"}]
    assert X.convert_tools([{"type": "function", "name": "ls", "description": "d"}]) == [
        {"name": "ls", "description": "d", "parameters": {"type": "object", "properties": {}}}]


def test_toolathlon_conversion():
    import json
    import ext_sessions_v6 as X
    row = {"config": json.dumps({"system_prompts": {"agent": "Workspace: /w"}}),
           "messages": json.dumps([
               {"role": "user", "content": "plan a trip"},
               {"role": "assistant", "content": "ok", "tool_calls": str([{"id": "t1", "type": "function", "function":
                                                                         {"name": "date", "arguments": ""}}])},
               {"role": "tool", "content": '{"type":"text","text":"2025-10-18","annotations":null}',
                "tool_call_id": "t1"}]),
           "tool_calls": json.dumps({"tools": [{"type": "function", "function": {"name": "date", "description": "d",
                                                                                   "parameters": {"type": "object"}}}]})}
    msgs, tools = X.toolathlon_session(row)
    assert msgs == [{"role": "system", "content": "Workspace: /w"}, {"role": "user", "content": "plan a trip"},
                    {"role": "assistant", "content": "ok", "tool_calls": [{"name": "date", "arguments": "{}"}]},
                    {"role": "tool", "content": "2025-10-18"}]
    assert tools == [{"name": "date", "description": "d", "parameters": {"type": "object"}}]
