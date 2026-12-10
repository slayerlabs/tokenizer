"""Tests of contamination_v6: 13-word overlap found across case and punctuation, 12 words not enough, counts per
domain, test splits read only through the module (with final=True)."""
import contamination_v6 as CT
import mix_v6 as MX

WORDS = [f"w{i}" for i in range(40)]


def test_ngram_hashes():
    assert len(CT.ngram_hashes(" ".join(WORDS[:12]))) == 0
    assert len(CT.ngram_hashes(" ".join(WORDS[:13]))) == 1
    assert len(CT.ngram_hashes(" ".join(WORDS))) == 28
    a = CT.ngram_hashes("W0, w1; w2 " + " ".join(WORDS[3:13]))
    b = CT.ngram_hashes(" ".join(WORDS[:13]))
    assert (a == b).all()  # case and punctuation ignored


def test_run_counts_and_removes():
    train = [" ".join(WORDS[:20]), "unrelated text " * 20]
    tests = [(["test_id", "c4_pl", 0, 0], "Polish", "prefix " + " ".join(WORDS[5:18]) + " suffix"),   # 13 shared
             (["test_id", "c4_pl", 1, 0], "Polish", " ".join(WORDS[25:40])),                          # none
             (["test_id", "c4_en", 0, 0], "English", " ".join(WORDS[0:12]) + " other words here"),    # 12 only
             (["bench", "en/web", 3, 0], "bench en/web", "x " + " ".join(WORDS[2:15]).upper())]       # 13 shared
    res = CT.run(iter(tests), iter(train), batch=4)
    assert res["per_domain"]["Polish"] == {"docs": 2, "contaminated": 1}
    assert res["per_domain"]["English"] == {"docs": 1, "contaminated": 0}
    assert res["per_domain"]["bench en/web"] == {"docs": 1, "contaminated": 1}
    assert res["remove"] == [["test_id", "c4_pl", 0, 0], ["bench", "en/web", 3, 0]]


def test_on_fixture_corpus(tiny_corpus):
    # the fixture's test_id row of each source is its first val row, never in train -> nothing contaminated
    # except through shared boilerplate; train rows repeat "<src> <i> ..." patterns, so only same-source text matches
    mix = MX.plan(tiny_corpus, "max", log=lambda *a: None)
    docs = list(CT.test_docs(tiny_corpus, ["test_id"]))
    assert docs and all(k[0] == "test_id" for k, _, _ in docs)
    res = CT.run(iter(docs), CT.train_texts(tiny_corpus, mix))
    assert sum(d["docs"] for d in res["per_domain"].values()) == len(docs)
    assert res["train_texts"] > 0


def test_session_docs(tmp_path):
    import json
    import contamination_v6 as CT
    f = tmp_path / "s.jsonl"
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "",
                                                 "tool_calls": [{"name": "ls", "arguments": '{"p": 1}'}]}]
    f.write_text(json.dumps({"id": "s1", "benchmark": "b", "messages": json.dumps(msgs),
                             "tools": json.dumps([{"name": "ls"}])}) + "\n")
    docs = list(CT.session_docs(f))
    assert [d[1] for d in docs] == ["ext b user", "ext b tool_call", "ext b tool definitions"]
    assert len({tuple(d[0]) for d in docs}) == 3
