"""chat_render gives the exact Slayer1B text of the dataset, without network.

Fixture: two whole-session cases of gangel/agent-sbx-slayer-tool-calling dataset04 (one Polish, one English) with the
`text` the dataset build rendered. Run (from GregA/): code/py.sh -m pytest code/test_chat_render.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chat_render as C  # noqa: E402

CASES = [json.loads(line) for line in
         (HERE / "testdata" / "cases.jsonl").read_text(encoding="utf-8").splitlines()]


def test_render_equals_dataset_text():
    assert len(CASES) == 2
    for case in CASES:
        assert C.render(case["messages"], case["tools"]) == case["text"], case["case_id"]


def test_segments_cover_text_apart_from_template():
    for case in CASES:
        seg = C.segments(case["messages"], case["tools"])
        assert set(seg) == set(C.SEGMENTS)
        assert seg["tool_definitions"] and seg["tool_calls"] and seg["tool_results"]
        content = sum(len(v) for v in seg.values())
        full = len(C.strip_markers(case["text"]))
        # the rest is role headers, newlines and the fixed tools header and footer
        assert 0 < full - content < 0.5 * full, case["case_id"]


def test_no_marker_left_after_stripping():
    for case in CASES:
        stripped = C.strip_markers(case["text"])
        assert not any(m in stripped for m in C.MARKERS)
        assert all(m not in v for v in C.segments(case["messages"], case["tools"]).values() for m in C.MARKERS)


def test_tool_call_json_round_trips():
    calls = [{"name": "srv__tool", "arguments": "{\"city\": \"Kraków\", \"n\": 3}"}]
    text = C.call_text(calls)
    assert text.startswith("<tool_call>\n") and text.endswith("\n</tool_call>")
    body = json.loads(text.removeprefix("<tool_call>\n").removesuffix("\n</tool_call>"))
    assert body == {"name": "srv__tool", "arguments": {"city": "Kraków", "n": 3}}
    assert "Kraków" in text  # ensure_ascii=False, as in the dataset
