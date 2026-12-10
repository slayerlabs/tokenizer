"""Two-stage SuperBPE core of GregA (stage-2 training with the spread filter), used by train_v6.py.

Stage 1 is ordinary byte-level BPE inside pre-tokenized pieces (train_v6.stage1). Stage 2 re-reads the stage-2 rows
with the wider stage-2 regex: every run of more than one stage-1 token inside one stage-2 piece becomes a sequence of
private characters (OFF + token id), a second BPE learns merges over those sequences, and its merges become
superword candidates appended to the stage-1 merges. The spread filter keeps a candidate only if it occurs in rows of
at least 10 different groups (make_val.group_key; codex grouped by project), so one long session cannot fill the
vocabulary with its own phrases.

Taken unchanged from the GregA v5.2 trainer; only the module constants became arguments.
"""
import collections
import json
import re

from tokenizers import Tokenizer, models, trainers

import common_v6 as K
import make_val as MV
from chat_render import MARKERS  # the 9 placeholder markers the trainer puts at ids 0-8 (dropped by finalize)

MAX_BYTES = 32  # longest token in bytes
MAX_SYM = 6  # longest stage-2 candidate in stage-1 tokens while learning
OFF = 0x10000  # stage-2 symbols: one private character per stage-1 token id
WORKDIR = re.compile(r"Working directory: ([^\n<]+?)\.?(?:<\|im_end\|>|\n)")
_WORD = re.compile("[^\u0109-\u010d\u0120]+")  # a run of non-whitespace in byte-level text (Ġ ĉ Ċ ċ Č č)


def with_regex(tok, regex):
    j = json.loads(tok.to_str())
    j["pre_tokenizer"]["pretokenizers"][0]["pattern"] = {"Regex": regex}
    return j


def batched(it, n=2000):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf




def group_of(source, row, by_project):
    """Spread-filter group: make_val.group_key, or the project (working directory) for codex with by_project."""
    if by_project and source == "codex":
        m = WORKDIR.search(row["text"][:3000])
        if m:
            return "project=" + m.group(1).strip()
    return MV.group_key(source, row)


def stage2_filtered(base, make_rows, regex2, flt, vocab_size, n_super, max_words=None):
    """Stage 2 with a spread filter: learn a longer stage-2 merge list, count every candidate superword in
    the stage-2 rows encoded with all candidates (merge ancestors included), keep candidates in merge order that
    pass `flt` until the vocabulary is full. make_rows(keys) streams the stage-2 rows.

    Counting on the segmentation with all candidates is conservative: the text of a rejected candidate is covered by
    other tokens in the final tokenizer, which were not credited with those rows, so the filter errs towards
    dropping, never towards keeping."""
    j = with_regex(base, regex2)
    piece_tok = Tokenizer.from_str(json.dumps(j))
    id2tok = {i: t for t, i in j["model"]["vocab"].items()}
    special = {piece_tok.token_to_id(m) for m in MARKERS}

    def sequences():
        for batch in batched(make_rows(False)):
            for e in piece_tok.encode_batch(batch, add_special_tokens=False):
                cur, wid = [], None
                for i, w in zip(e.ids, e.word_ids):
                    if w != wid or w is None or i in special:
                        if len(cur) > 1:
                            yield "".join(chr(OFF + k) for k in cur)
                        cur, wid = [], w
                    if w is not None and i not in special:
                        cur.append(i)
                if len(cur) > 1:
                    yield "".join(chr(OFF + k) for k in cur)

    alphabet = [chr(OFF + i) for i in sorted(id2tok) if i not in special]
    st2 = Tokenizer(models.BPE())
    st2.train_from_iterator(sequences(), trainers.BpeTrainer(
        vocab_size=len(alphabet) + 2 * n_super + 4096, initial_alphabet=alphabet, limit_alphabet=len(alphabet),
        max_token_length=MAX_SYM, min_frequency=2, show_progress=False))
    s2 = json.loads(st2.to_str())["model"]["merges"]
    del st2, piece_tok
    K.release()
    text_of = lambda sym: "".join(id2tok[ord(c) - OFF] for c in sym)
    base_vocab = dict(j["model"]["vocab"])
    base_merges = [list(m) if isinstance(m, list) else m.split(" ") for m in j["model"]["merges"]]
    first = len(base_vocab)
    assert sorted(base_vocab.values()) == list(range(first))
    cvocab, cand, skipped = dict(base_vocab), [], collections.Counter()
    for m in s2:  # every usable candidate, in merge order, no vocabulary limit
        a, b = m if isinstance(m, list) else m.split(" ")
        A, B = text_of(a), text_of(b)
        if A not in cvocab or B not in cvocab:
            skipped["parts not in vocabulary"] += 1
        elif A + B in cvocab:
            skipped["already a token"] += 1
        elif len(A + B) > MAX_BYTES:
            skipped["longer than 32 bytes"] += 1
        elif max_words and len(_WORD.findall(A + B)) > max_words:
            skipped[f"more than {max_words} words"] += 1
        else:
            cvocab[A + B] = len(cvocab)
            cand.append((A, B))
    del s2
    anc = []
    for A, B in cand:
        s_ = {first + len(anc)}
        for part in (A, B):
            if cvocab[part] >= first:
                s_ |= anc[cvocab[part] - first]
        anc.append(frozenset(s_))
    ctok = Tokenizer.from_str(json.dumps(dict(j, model=dict(j["model"], vocab=cvocab,
                                                            merges=base_merges + [list(c) for c in cand]))))
    kind, need = flt
    groups = collections.defaultdict(set)
    sources = collections.defaultdict(set)
    group_ok = set()
    for batch in batched(make_rows(True)):
        for (src, grp, _), e in zip(batch, ctok.encode_batch([x[2] for x in batch], add_special_tokens=False)):
            used = set()
            for i in set(e.ids):
                if i >= first:
                    used |= anc[i - first]
            for i in used:
                sources[i].add(src)
                if i not in group_ok:
                    g = groups[i]
                    g.add((src, grp))
                    if len(g) >= 10:
                        group_ok.add(i)
                        del groups[i]
    del ctok, groups
    K.release()
    passes = {"groups": lambda i: i in group_ok, "sources": lambda i: len(sources[i]) >= need}[kind]
    assert kind != "groups" or need == 10
    vocab, merges, used = dict(base_vocab), list(base_merges), 0
    for k, (A, B) in enumerate(cand):
        if len(vocab) >= vocab_size:
            break
        used = k + 1
        if A not in vocab or B not in vocab:
            skipped["parts filtered out"] += 1
        elif not passes(first + k):
            skipped[f"fewer than {need} {kind}"] += 1
        else:
            vocab[A + B] = len(vocab)
            merges.append([A, B])
    assert len(vocab) == vocab_size, f"candidate list ran out: {len(vocab)} of {vocab_size}"
    stats = {"candidates": len(cand), "candidates_used": used, "candidates_in_10_groups": len(group_ok),
             "candidates_in_2_sources": sum(len(sources[first + n]) >= 2 for n in range(len(cand)))}
    j["model"] = dict(j["model"], vocab=vocab, merges=merges)
    return Tokenizer.from_str(json.dumps(j, ensure_ascii=False)), dict(skipped), stats
