"""Testy superbpe.py: wzorce, rownowaznosc kodowania, determinizm, rodzina zagniezdzona."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

import pytest
import regex
from tokenizers import Tokenizer

from tokenizer_lab import superbpe as sb
from tokenizer_lab import train
from tokenizer_lab.evaluate import special_ids

PL = ["zażółć", "gęślą", "jaźń", "łódź", "szkoła", "dziecko", "mówić", "świat", "żółw", "mąka", "pisać", "książka"]
EN = ["the", "model", "token", "language", "learning", "small", "vocabulary", "cost", "of", "in", "and", "with"]
CODE = ["def f(x):", "    return x + 1", "for i in range(10):", "print('ok')", "    if x == None:", "}\n"]
AGENT = ['{"tool": "search", "query": "tokenizer"}', "<|im_start|>assistant", "<|im_end|>", "<|tool_call_start|>"]


def make_text(n_lines: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for _ in range(n_lines):
        r = rng.random()
        if r < 0.4:
            out.append(" ".join(rng.choice(PL) for _ in range(rng.randint(3, 9))) + rng.choice(["", ".", ",", " 2024"]))
        elif r < 0.7:
            out.append(" ".join(rng.choice(EN) for _ in range(rng.randint(3, 9))) + rng.choice(["", ".", " 12345"]))
        elif r < 0.85:
            out.append(rng.choice(CODE))
        elif r < 0.95:
            out.append(rng.choice(AGENT))
        else:
            out.append("")
    return "\n".join(out) + "\n"


@pytest.fixture(scope="session")
def special_file(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("spec") / "special.json"
    p.write_text(json.dumps({"block_size": 16, "named": ["<|eot|>", "<|im_start|>", "<|im_end|>", "<|tool_call_start|>"]}))
    return p


@pytest.fixture(scope="session")
def corpus_pl_file(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("korpus_super")
    p = d / "train_pl_a.txt"
    p.write_text(make_text(5000, 1), encoding="utf-8")
    return p


def build(tmp_path_factory, name, corpus, special_file, *extra) -> Path:
    out = tmp_path_factory.mktemp(name)
    argv = ["--input", str(corpus), "--special-tokens", str(special_file), "--output", str(out), *extra]
    assert sb.main(argv) == 0
    return out


@pytest.fixture(scope="session")
def tok64(tmp_path_factory, corpus_pl_file, special_file) -> Path:
    return build(tmp_path_factory, "t64", corpus_pl_file, special_file,
                 "--base-vocab", "330", "--total-vocab", "700", "--nfd-frac", "0.3")


@pytest.fixture(scope="session")
def tok128(tmp_path_factory, corpus_pl_file, special_file, tok64) -> Path:
    return build(tmp_path_factory, "t128", corpus_pl_file, special_file,
                 "--total-vocab", "1000", "--nest-from", str(tok64))


# --- wzorce ---------------------------------------------------------------------------------


def test_cyfry_trzy_warianty():
    for mode, expected in [("single", ["1", "2", "3", "4", "5", "6", "7"]),
                           ("group3_left", ["123", "456", "7"]),
                           ("group3_right", ["1", "234", "567"])]:
        pat = sb.wide_pattern("line", mode)
        assert regex.findall(pat, "1234567") == expected, mode
        assert regex.findall(sb.base_pattern("o200k-nl", mode), "1234567") == expected, mode


def test_zakres_line_nie_przechodzi_przez_nowa_linie_cyfre_wciecie_i_dwie_spacje():
    pat = sb.wide_pattern("line", "single")
    chunks = regex.findall(pat, "to jest, test\n    wciecie x 12 a  b\n")
    assert chunks[0] == "to jest, test"
    assert "\n" in chunks[1]
    assert all("\n" not in c for c in chunks if c.strip())
    assert not any(re.search(r"\d", c) and len(c) > 1 for c in chunks)
    assert not any("  " in c and c.strip() for c in chunks)
    assert "".join(chunks) == "to jest, test\n    wciecie x 12 a  b\n"


def test_zakres_words4_tnie_po_czterech_slowach():
    chunks = regex.findall(sb.wide_pattern("words4", "single"), "a b c d e f g h i")
    assert chunks == ["a b c d", " e f g h", " i"]
    assert regex.findall(sb.wide_pattern("line", "single"), "a b c d e f g h i") == ["a b c d e f g h i"]


@pytest.mark.parametrize("scope", ["line", "words4"])
@pytest.mark.parametrize("digits", ["single", "group3_left", "group3_right"])
def test_szeroki_regex_jest_zgrubieniem_bazowego(scope, digits):
    text = make_text(400, 3) + "\tfoo\t(bar)  x  \n \n  tab\there.\n\nfoo.\r\nbar/ baz 1 2 3\n"
    texts = [text[i : i + 5000] for i in range(0, len(text), 5000)]
    assert sb.check_coarsening(sb.base_pattern("o200k-nl", digits), sb.wide_pattern(scope, digits), texts) == []


def test_oryginalny_o200k_nie_jest_zgrubieniem_i_check_to_wykrywa():
    # w o200k galaz interpunkcji dokleja nowa linie: szeroki regex ma granice, ktorej baza nie ma
    bad = sb.check_coarsening(sb.base_pattern("o200k", "single"), sb.wide_pattern("line", "single"), ["foo.\nbar\n"])
    assert bad


@pytest.mark.parametrize("digits", ["single", "group3_right"])
def test_hf_i_regex_tna_tak_samo(digits):
    from tokenizers import Regex, pre_tokenizers

    pat = sb.wide_pattern("line", digits)
    pre = pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False)
    text = make_text(300, 5) + "x  y\n\n  z 12345678 \t t u\r\nend"
    hf = [s for s, _ in pre.pre_tokenize_str(text)]
    assert hf == regex.findall(pat, text)


# --- trening, rownowaznosc, determinizm ------------------------------------------------------


def test_uklad_id_i_specjalne(tok64):
    tok = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    cfg = json.loads((tok64 / "config.json").read_text())
    assert cfg["id_space"] == 700 and cfg["special_block_start"] == 684
    assert tok.token_to_id("<|eot|>") == 684 and tok.token_to_id("<|reserved_11|>") == 699
    assert tok.id_to_token(684) == "<|eot|>"
    ids = tok.encode("a <|im_start|> b").ids
    assert 685 in ids
    assert cfg["n_stage2_merges_done"] == cfg["n_stage2_merges_requested"] > 100
    assert cfg["n_merges_total"] == cfg["n_base_merges"] + cfg["n_stage2_merges_done"]
    assert len(cfg["inputs"][0]["sha256"]) == 64


def test_kodowanie_pliku_rowne_dwuetapowemu_na_1000_dokumentach(tok64):
    tok = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    cfg = json.loads((tok64 / "config.json").read_text())
    vocab, merges = sb.model_parts(tok)
    rng = random.Random(9)
    docs = []
    text = make_text(2000, 11)
    lines = text.splitlines(keepends=True)
    for _ in range(500):
        k = rng.randint(1, 6)
        s = rng.randint(0, len(lines) - k)
        docs.append("".join(lines[s : s + k]))
    docs += [unicodedata.normalize("NFD", d) for d in docs[:200]]
    from tokenizer_lab.gates import make_fuzz

    docs += [d.replace("<|", "< |") for d in make_fuzz(300, 4)]  # fuzz bez napisow specjalnych
    docs = [d.replace("<|", "< |") for d in docs]  # napisy specjalne tu nie sa tematem (HF je wyodrebnia)
    assert len(docs) == 1000
    for d in docs:
        ref = sb.encode_reference(d, cfg["wide_pattern"], vocab, merges, cfg["n_base_merges"])
        assert tok.encode(d, add_special_tokens=False).ids == ref
        assert tok.decode(ref) == d


def test_tokeny_etapu_2_to_superwordy(tok64):
    tok = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    cfg = json.loads((tok64 / "config.json").read_text())
    u2b = {v: k for k, v in sb.bytes_to_unicode().items()}
    first_stage2 = cfg["n_base_merges"] + 256
    texts = []
    for s, i in tok.get_vocab().items():
        if first_stage2 <= i < cfg["special_block_start"]:
            texts.append(bytes(u2b[c] for c in s).decode("utf-8", errors="ignore"))
    assert len(texts) == cfg["n_stage2_merges_done"]
    # superword = token z biala spacja w srodku (nie tylko na poczatku); baza tego nie umie
    assert sum(1 for t in texts if " " in t[1:] and t.strip()) > 10
    assert not any("\n" in t.strip("\n") for t in texts)


def test_determinizm_dwie_budowy_ten_sam_sha(tmp_path_factory, corpus_pl_file, special_file, tok64):
    again = build(tmp_path_factory, "t64b", corpus_pl_file, special_file,
                  "--base-vocab", "330", "--total-vocab", "700", "--nfd-frac", "0.3")
    a = json.loads((tok64 / "config.json").read_text())["tokenizer_json_sha256"]
    b = json.loads((again / "config.json").read_text())["tokenizer_json_sha256"]
    assert a == b
    assert (tok64 / "tokenizer.json").read_bytes() == (again / "tokenizer.json").read_bytes()


def test_zaden_zwykly_token_nie_zawiera_napisu_specjalnego(tok64):
    tok = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    names = [t.content for t in tok.get_added_tokens_decoder().values()]
    assert "<|im_start|>" in names
    u2b = {v: k for k, v in sb.bytes_to_unicode().items()}
    special = set(tok.get_added_tokens_decoder())
    for s, i in tok.get_vocab().items():
        if i in special:
            continue
        txt = bytes(u2b[c] for c in s).decode("utf-8", errors="ignore")
        assert not any(n in txt for n in names), s
    cfg = json.loads((tok64 / "config.json").read_text())
    assert cfg["prepared_inputs"][0]["special_strings_replaced"] > 0


def test_nfd_dopisane_tylko_dla_plikow_pl(tmp_path):
    pl = tmp_path / "train_pl_x.txt"
    en = tmp_path / "train_en_x.txt"
    body = "Zażółć gęślą jaźń\nkolejna linia\n\n" * 50
    pl.write_text(body, encoding="utf-8")
    en.write_text(body, encoding="utf-8")
    files, stats = sb.prepare_inputs([pl, en], tmp_path / "prep", re.compile("zzz"), 0.5, re.compile(sb.DEFAULT_PL_PATTERN))
    assert stats[0]["is_pl"] and not stats[1]["is_pl"]
    assert 5 < stats[0]["nfd_paragraphs_appended"] < 45 and stats[1]["nfd_paragraphs_appended"] == 0
    nfd_file = [f for f in files if f.suffix == ".nfd"][0]
    assert unicodedata.is_normalized("NFD", nfd_file.read_text(encoding="utf-8"))
    files2, stats2 = sb.prepare_inputs([pl], tmp_path / "prep2", re.compile("zzz"), 0.5, re.compile(sb.DEFAULT_PL_PATTERN))
    assert stats2[0]["nfd_paragraphs_appended"] == stats[0]["nfd_paragraphs_appended"]  # deterministyczne


def test_etap2_rowny_naiwnemu_trenerowi():
    """Przyrostowy kopiec vs naiwne przeliczanie wszystkiego co krok (te same reguly i remisy)."""
    rng = random.Random(2)
    base = {chr(97 + i): i for i in range(8)}
    tokstr = {i: c for c, i in base.items()}
    chunks = {}
    for _ in range(400):
        seq = tuple(rng.randint(0, 7) for _ in range(rng.randint(2, 12)))
        chunks[seq] = chunks.get(seq, 0) + rng.randint(1, 3)
    import collections

    st = sb.Stage2(collections.Counter(chunks), tokstr, {}, set(tokstr.values()), 8, max_bytes=6, min_count=2, reach_pattern=None)
    st.run(60)

    # naiwnie
    words = {k: v for k, v in chunks.items()}
    ts = dict(tokstr)
    vocab = set(ts.values())
    nxt = 8
    naive = []
    seqs = [(list(k), v) for k, v in words.items()]
    seqs.sort()
    for _ in range(60):
        counts = {}
        for w, c in seqs:
            for p in zip(w, w[1:]):
                if len(ts[p[0]]) + len(ts[p[1]]) <= 6 and ts[p[0]] + ts[p[1]] not in vocab:
                    counts[p] = counts.get(p, 0) + c
        cand = [(-c, p) for p, c in counts.items() if c >= 2]
        if not cand:
            break
        _, (a, b) = min(cand)
        ts[nxt] = ts[a] + ts[b]
        vocab.add(ts[nxt])
        naive.append((ts[a], ts[b]))
        new = []
        for w, c in seqs:
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                    out.append(nxt)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new.append((out, c))
        seqs = new
        nxt += 1
    assert st.new_merges == naive
    assert len(naive) > 20


# --- rodzina zagniezdzona ------------------------------------------------------------------


def test_rodzina_prefiks_id_i_scalen(tok64, tok128):
    t64 = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    t128 = Tokenizer.from_file(str(tok128 / "tokenizer.json"))
    v64, m64 = sb.model_parts(t64)
    v128, m128 = sb.model_parts(t128)
    assert all(v128[s] == i for s, i in v64.items())  # te same ID (w tym specjalne 684-699)
    assert m128[: len(m64)] == m64 and len(m128) > len(m64)
    new_ids = sorted(i for s, i in v128.items() if s not in v64)
    assert new_ids[0] == 700 and new_ids[-1] == 999 and len(new_ids) == 300
    assert t128.token_to_id("<|im_end|>") == t64.token_to_id("<|im_end|>") == 686
    # specjalne zostaja w bloku 64k: ID 700-999 sa zwykle
    assert not any(700 <= i < 1000 for i in special_ids(t128))
    cfg = json.loads((tok128 / "config.json").read_text())
    assert cfg["nested_from"]["parent_id_space"] == 700 and cfg["id_space"] == 1000


def test_rodzina_kazdy_nowy_token_to_sklejka_tokenow_64k(tok64, tok128):
    t64 = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    t128 = Tokenizer.from_file(str(tok128 / "tokenizer.json"))
    v64, _ = sb.model_parts(t64)
    v128, m128 = sb.model_parts(t128)
    parts = {a + b: (a, b) for a, b in m128}

    def decompose(s: str) -> list[str]:
        if s in v64:
            return [s]
        a, b = parts[s]
        return decompose(a) + decompose(b)

    for s, i in v128.items():
        if s not in v64:
            assert "".join(decompose(s)) == s
            assert all(x in v64 for x in decompose(s))


def test_rodzina_kodowanie_poprawne_i_nie_dluzsze(tok64, tok128):
    t64 = Tokenizer.from_file(str(tok64 / "tokenizer.json"))
    t128 = Tokenizer.from_file(str(tok128 / "tokenizer.json"))
    text = make_text(500, 21)
    e64 = t64.encode(text).ids
    e128 = t128.encode(text).ids
    assert t128.decode(e128, skip_special_tokens=False) == text
    assert len(e128) < len(e64)
    cfg = json.loads((tok128 / "config.json").read_text())
    vocab, merges = sb.model_parts(t128)
    clean = text.replace("<|", "< |")
    assert t128.encode(clean).ids == sb.encode_reference(clean, cfg["wide_pattern"], vocab, merges, cfg["n_base_merges"])


def test_zagniezdzenie_dziedziczy_parametry_i_odrzuca_konflikt(tmp_path, corpus_pl_file, special_file, tok64):
    with pytest.raises(SystemExit):
        sb.main(["--input", str(corpus_pl_file), "--output", str(tmp_path / "x"), "--total-vocab", "900",
                 "--nest-from", str(tok64), "--scope", "words4"])


def test_brak_scalen_konczy_sie_bledem(tmp_path, special_file):
    tiny = tmp_path / "tiny.txt"
    tiny.write_text("abc abc abc\n" * 20, encoding="utf-8")
    with pytest.raises(SystemExit):
        sb.main(["--input", str(tiny), "--special-tokens", str(special_file), "--base-vocab", "260",
                 "--total-vocab", "2000", "--output", str(tmp_path / "o")])


def test_max_token_bytes_i_train_py_dodatki(tmp_path, corpus_pl_file):
    tok = train.train_tokenizer([corpus_pl_file], 400, "o200k", [], max_token_length=4)
    v = tok.get_vocab()
    assert max(len(s) for s in v) <= 4
    t2 = train.train_tokenizer([corpus_pl_file], 400, "o200k", [], pattern=sb.wide_pattern("line", "single"))
    assert t2.get_vocab_size() > 256


# --- osie ablacji E-004: kazda kombinacja musi sie zbudowac i przejsc bramki ---------------------


@pytest.mark.parametrize("scope,digits,every", [
    ("words4", "single", 1), ("line", "group3_left", 1), ("line", "group3_right", 1),
    ("words4", "group3_right", 3), ("line", "single", 4),
])
def test_osie_ablacji_buduja_sie_i_przechodza_bramki(tmp_path, corpus_pl_file, special_file, scope, digits, every):
    from tokenizer_lab import gates

    out = tmp_path / "o"
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "700", "--scope", scope, "--digits", digits,
                    "--stage2-sample-every", str(every)]) == 0
    from tokenizer_lab import harden

    hd = out.with_name(out.name + "_hard")
    harden.harden(out, hd)
    res = gates.run_gates(hd / "tokenizer.json", fuzz_n=1500)
    assert res["hard_gates_pass"], res
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    cfg = json.loads((out / "config.json").read_text())
    vocab, merges = sb.model_parts(tok)
    for d in make_text(200, 5).replace("<|", "< |").split("\n\n") + ["1234567 89 x12y\n", "a b c d e f g h i j"]:
        assert tok.encode(d, add_special_tokens=False).ids == sb.encode_reference(
            d, cfg["wide_pattern"], vocab, merges, cfg["n_base_merges"])
    assert cfg["scope"] == scope and cfg["digits"] == digits and cfg["stage2_sample_every"] == every
    if scope == "words4":
        u2b = {v: k for k, v in sb.bytes_to_unicode().items()}
        for s_, i in tok.get_vocab().items():
            if i < cfg["special_block_start"]:
                txt = bytes(u2b[c] for c in s_).decode("utf-8", errors="ignore")
                assert len(txt.split()) <= 4 or not txt.strip()


def test_zagniezdzony_128k_deterministyczny_i_nazwy_z_rodzica(tmp_path_factory, corpus_pl_file, special_file, tok64, tok128):
    again = build(tmp_path_factory, "t128b", corpus_pl_file, special_file,
                  "--total-vocab", "1000", "--nest-from", str(tok64))
    assert (tok128 / "tokenizer.json").read_bytes() == (again / "tokenizer.json").read_bytes()
    cfg = json.loads((again / "config.json").read_text())
    parent = json.loads((tok64 / "config.json").read_text())
    assert cfg["special_ids"] == parent["special_ids"]
    assert cfg["special_tokens_sha256"] == parent["special_tokens_sha256"]


# --- E-004: wariant bez superwordow i wariant "nowa linia z wcieciem" --------------------------


def test_nl_indent_sklada_nowa_linie_z_wcieciem_w_jeden_kawalek():
    text = "def f(x):\n    return x\n\t\tfoo\n\n        bar\n"
    for pat in (sb.base_pattern("o200k-nl", "single", True), sb.wide_pattern("line", "single", True)):
        chunks = regex.findall(pat, text)
        assert "\n    " in chunks and "\n\t\t" in chunks and "\n\n        " in chunks
        assert "".join(chunks) == text
    # bez opcji nowa linia i wciecie sa osobno
    plain = regex.findall(sb.base_pattern("o200k-nl", "single"), "a\n    return")
    assert plain[:3] == ["a", "\n", "   "]
    # powyzej 16 znakow wciecia reszta idzie osobno, tekst sie nie gubi
    long = "x\n" + " " * 20 + "y"
    assert "".join(regex.findall(sb.wide_pattern("line", "single", True), long)) == long
    assert "\n" + " " * 16 in regex.findall(sb.wide_pattern("line", "single", True), long)


@pytest.mark.parametrize("scope", ["line", "words4"])
@pytest.mark.parametrize("digits", ["single", "group3_right"])
def test_nl_indent_szeroki_regex_jest_zgrubieniem_bazowego(scope, digits):
    text = (make_text(400, 3) + "\tfoo\t(bar)  x  \n \n  tab\there.\n\nfoo.\r\nbar/ baz 1 2 3\n"
            + "x\n" + " " * 20 + "y\n\t\t\t\tz\n    \n    w\r\n  q\n")
    texts = [text[i : i + 5000] for i in range(0, len(text), 5000)]
    assert sb.check_coarsening(sb.base_pattern("o200k-nl", digits, True), sb.wide_pattern(scope, digits, True), texts) == []


def test_nl_indent_hf_i_regex_tna_tak_samo():
    from tokenizers import Regex, pre_tokenizers

    for pat in (sb.base_pattern("o200k-nl", "single", True), sb.wide_pattern("line", "single", True)):
        pre = pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False)
        text = make_text(300, 6) + "x\n    y\n\t\tz\r\n  \n   w\n" + "q\n" + " " * 30 + "r"
        assert [s for s, _ in pre.pre_tokenize_str(text)] == regex.findall(pat, text)


def check_variant(out: Path, scope: str, nl_indent: bool) -> dict:
    from tokenizer_lab import gates

    from tokenizer_lab import harden

    hd = out.with_name(out.name + "_hard")
    harden.harden(out, hd)
    res = gates.run_gates(hd / "tokenizer.json", fuzz_n=1500)
    assert res["hard_gates_pass"], res
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    cfg = json.loads((out / "config.json").read_text())
    vocab, merges = sb.model_parts(tok)
    docs = make_text(200, 5).replace("<|", "< |").split("\n\n") + [
        "1234567 89 x12y\n", "a b c d e f g h i j", "def f():\n    if x:\n        return 1\n\t\tz\n" + " " * 20 + "w\n"]
    for d in docs:
        assert tok.encode(d, add_special_tokens=False).ids == sb.encode_reference(
            d, cfg["wide_pattern"], vocab, merges, cfg["n_base_merges"])
        assert tok.decode(tok.encode(d, add_special_tokens=False).ids) == d
    assert cfg["scope"] == scope and cfg["nl_indent"] is nl_indent
    return cfg


def test_bez_superwordow_to_zwykle_bpe_na_regexie_bazy(tmp_path, corpus_pl_file, special_file):
    out = tmp_path / "none"
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(out),
                    "--base-vocab", "999", "--total-vocab", "500", "--scope", "none", "--nfd-frac", "0.3"]) == 0
    cfg = check_variant(out, "none", False)
    assert cfg["wide_pattern"] == cfg["base_pattern"]  # jeden regex: baza
    assert cfg["n_stage2_merges_done"] == 0 and cfg["n_stage2_merges_requested"] == 0
    assert cfg["actual_regular_tokens"] == 500 - 16  # cala pojemnosc w bazie (--base-vocab ignorowane)
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    pre = json.loads(tok.to_str())["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    assert pre == cfg["base_pattern"]
    # zaden token nie zawiera spacji w srodku slowa-frazy (superwordow nie ma)
    u2b = {v: k for k, v in sb.bytes_to_unicode().items()}
    for s_, i in tok.get_vocab().items():
        if i < cfg["special_block_start"]:
            txt = bytes(u2b[c] for c in s_).decode("utf-8", errors="ignore")
            assert len(txt.split()) <= 1 or not txt.strip()


def test_bez_superwordow_zwykly_o200k_vs_o200k_nl_to_inny_regex(tmp_path, corpus_pl_file, special_file):
    cfgs = {}
    for name in ("o200k", "o200k-nl"):
        out = tmp_path / name
        assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(out),
                        "--total-vocab", "400", "--scope", "none", "--pretokenizer", name]) == 0
        cfgs[name] = check_variant(out, "none", False)
    assert cfgs["o200k"]["base_pattern"] != cfgs["o200k-nl"]["base_pattern"]
    assert cfgs["o200k"]["actual_regular_tokens"] == cfgs["o200k-nl"]["actual_regular_tokens"] == 384


def test_nl_indent_buduje_sie_i_przechodzi_bramki(tmp_path, corpus_pl_file, special_file):
    out = tmp_path / "nli"
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "700", "--nl-indent", "--nfd-frac", "0.3"]) == 0
    cfg = check_variant(out, "line", True)
    assert r"[ \t]{0,16}" in cfg["base_pattern"] and r"[ \t]{0,16}" in cfg["wide_pattern"]


def test_rodzina_zagniezdzona_dziedziczy_nl_indent_i_odrzuca_konflikt(tmp_path, tmp_path_factory, corpus_pl_file, special_file):
    p64 = tmp_path / "p64"
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(p64),
                    "--base-vocab", "330", "--total-vocab", "700", "--nl-indent"]) == 0
    with pytest.raises(SystemExit):  # rodzic z wcieciem, dziecko bez flagi
        sb.main(["--input", str(corpus_pl_file), "--output", str(tmp_path / "bad"), "--total-vocab", "900",
                 "--nest-from", str(p64)])
    p128 = tmp_path / "p128"
    assert sb.main(["--input", str(corpus_pl_file), "--output", str(p128), "--total-vocab", "900",
                    "--nest-from", str(p64), "--nl-indent"]) == 0
    c64 = json.loads((p64 / "config.json").read_text())
    c128 = json.loads((p128 / "config.json").read_text())
    assert c128["wide_pattern"] == c64["wide_pattern"] and c128["nl_indent"] is True
    check_variant(p128, "line", True)


def test_nest_z_rodzica_bez_superwordow_jest_odrzucone(tmp_path, corpus_pl_file, special_file):
    p64 = tmp_path / "n64"
    assert sb.main(["--input", str(corpus_pl_file), "--special-tokens", str(special_file), "--output", str(p64),
                    "--total-vocab", "400", "--scope", "none"]) == 0
    with pytest.raises(SystemExit):
        sb.main(["--input", str(corpus_pl_file), "--output", str(tmp_path / "n128"), "--total-vocab", "900",
                 "--nest-from", str(p64)])
