# GregA code: pipeline and design decisions

All code of the GregA tokenizers from v6 on, run from `GregA/`. The corpus scripts (`download.py`, `probe_hf.py`,
`build_corpus.py`, `build_corpus_v2.py`, `make_val.py`, `build_v3.py`, `stats_v3.py`, `bom_v3.py`) pin their packages
in inline script metadata and run with `uv run code/<script>.py`; the corpus `bom.json` records the exact sequence.
Everything else runs through `code/py.sh` (pinned packages, isolated Python, because the scripts read downloaded
data):

```sh
code/py.sh code/<script>.py ...
uv run code/download.py work               # baselines and chat templates
code/py.sh code/download_bench_v6.py punkt  # NLTK data of the word count; without these, the tests that need them are skipped
code/py.sh -m pytest code -q
```

## Paths

| variable | default | holds |
|---|---|---|
| `GREGA_DATA` | `GregA/data/` | downloaded datasets and the built corpora v1, v2, v3 |
| `GREGA_WORK` | `GregA/work/` | builds, results and run logs, baseline tokenizers, chat templates |
| `LLAMACPP_UPSTREAM` | `GREGA_WORK/llama.cpp-upstream-0a59041a` | stock llama.cpp at `0a59041a`, built for CPU |

None of them is part of the repository. The shell commands below assume:

```sh
cd GregA
export GREGA_DATA=${GREGA_DATA:-$PWD/data} GREGA_WORK=${GREGA_WORK:-$PWD/work}
export LLAMACPP_UPSTREAM=${LLAMACPP_UPSTREAM:-$GREGA_WORK/llama.cpp-upstream-0a59041a}
export SPACE=${SPACE:-$GREGA_WORK/multilingual-tokenizer-leaderboard}
```

 Every run writes a JSON log to `GREGA_WORK/results/` with the `tokenizers`
version, the SHA-256 of the corpus `bom.json` and of every tokenizer read or written, the regexes, the parameters,
peak RSS and time.

## Pipeline

1. **Corpus v1** (`build_corpus.py`): agent sessions (`dataset05` of gangel/agent-sbx-slayer-tool-calling, MCP-Atlas,
   Playwright MCP, Codex tool use, ToolBench, Terminal-Bench, Hermes agent) and general text (C4 pl / en, FineWeb-2
   pl), each at a pinned Hub revision. `make_val.py` then picks the `val` rows by group (session, task or server), so
   no group is in two splits.
2. **Corpus v2** (`build_corpus_v2.py`): corpus v1 plus SpeakLeash (Polish, quality HIGH) and English Wikipedia.
3. **Corpus v3** (`download.py small|stack`, `build_v3.py <stage>`, `stats_v3.py`, `bom_v3.py`): `dataset04` of
   gangel/agent-sbx-slayer-tool-calling added, the agent sources re-read and reduced to their message bodies
   (`bodies.py`, decision 10), FineWeb-2 in seven more languages, The Stack v2 (edu-filtered) in ten languages, MCP
   tool definitions (verified-mcp-tools), and the `test_ood` sets of tool definitions. `bom_v3.py` writes the corpus
   bill of materials (`bom.json`): every source with its revision, licence, input files and SHA-256.
4. **Training mix** (`mix_v6.py`, decision 12): rows picked by a hash rank of the row key, so the same budget always
   gives the same rows.
5. **Training** (`train_v6.py`, `superbpe.py`, `regexes_v6.py`): two-stage SuperBPE.
6. **Measurement**: `checks_v6.py` (hygiene), `eval_v6.py` (compression and fertility per domain, the
   eduagarcia/multilingual_tokenizer_benchmark through `leaderboard_v6.py`), `contamination_v6.py` (13-word overlap),
   `llamacpp_v6.py` (ids of HF vs stock llama.cpp), `run_leaderboard_space.py` (the leaderboard's own evaluator),
   `chatouteval_v6.py` with `ext_sessions_v6.py` (whole agent sessions in three chat formats).

`download.py work` puts the pinned baselines (Slayer v9.1 64k and 128k) and chat templates into `GREGA_WORK`;
`download_bench_v6.py bench` fetches the benchmark, `download_bench_v6.py punkt` the NLTK data of its word count.
`llamacpp_v6.py` needs a stock llama.cpp:

```sh
git clone https://github.com/ggml-org/llama.cpp "$LLAMACPP_UPSTREAM"
(cd "$LLAMACPP_UPSTREAM" && git checkout 0a59041a37667478c8dd35f5b37ed264455372ef \
    && cmake -B build && cmake --build build --target llama-tokenize -j)
```

## The published v6 tokenizers

Both are design runs (`--name`: `val` rows left out of training) of variant C on the whole training mix (budget
`max`, 5.15 G characters):

```sh
code/py.sh code/train_v6.py --regex C --vocab 65536 --name c-native-64k                # grega-multi-v6.0c-64k
code/py.sh code/train_v6.py --regex C --vocab 131072 --drop-fffd --name c-native-128k  # grega-multi-v6.0c-128k
```

About 15 minutes and 11 GB peak RSS each, run under `systemd-run --user --scope -p MemoryMax=18G`.

The published files, their `bom-v6.json` and their `transformers` config are in `published/v6.0c/`
(v5.2: `published/v5.2/`). `code/bom_v6.py` writes `published/v6.0c/bom-v6.json` from the two training logs, the corpus-v3 `bom.json` and the published
files (it checks that their SHA-256 match the logs).

## Comparison in the README

The leaderboard's own evaluator, offline, one run over ten directories, each with `tokenizer.json`,
`tokenizer_config.json` and `special_tokens_map.json`: Ania `Ania/tok64k/tokenizer.json` and `tokenizer-128k.json`
(config files of Slayer v9.1 64k), pOnczek `Aleksander O/pOnczek/tokenizer-v3-{64k,128k}.json` (its own config),
Slayer v9.1 from `download.py work`, GregA v5.2 (its own config) and v6.0c (the files of the Hugging Face repos).

```sh
git clone https://huggingface.co/spaces/eduagarcia/multilingual-tokenizer-leaderboard "$SPACE"
git -C "$SPACE" checkout a2366b928f337b0cbc68d8dc029d5d5f141bc6ff
(cd "$SPACE" && UV_PROJECT_ENVIRONMENT="$SPACE/.venv" uv sync --frozen)
code/py.sh code/download_bench_v6.py bench                # benchmark @ 74fa5907 into GREGA_DATA
"$SPACE/.venv/bin/python" -I code/run_leaderboard_space.py DIR... --space "$SPACE" \
    --bench "$GREGA_DATA/multilingual-tokenizer-benchmark-74fa5907" --out OUT
```

A language row is the sum over its `standard` rows (`total_chars / total_tokens`, `total_tokens / total_words`);
parity is the `parity` row's tokens over the tokenizer's own English `parity` tokens.

## Chat-format measurement in the README

`chatouteval_v6.py` renders whole agent sessions with the Slayer, LFM2 and LFM3 chat templates (`download.py work`),
removes the special tokens of the format's own tokenizer and counts characters per token. It reads test data, so it
needs `--final`. External sessions are converted first by `ext_sessions_v6.py`:

```sh
hf download --repo-type dataset Exgentic/agent-llm-traces-v2 --revision a66623128fe567c67c3cc467642c671a465f8fc2 \
    --local-dir "$GREGA_DATA/exgentic-agent-llm-traces-v2-a6662312"
hf download --repo-type dataset hkust-nlp/Toolathlon-Trajectories --revision 6194034105bc27fa438447172be0e7b4e35396e4 \
    --include '*_1.jsonl' --local-dir "$GREGA_DATA/toolathlon-trajectories-61940341"
code/py.sh code/ext_sessions_v6.py --source exgentic --per-cell 10
code/py.sh code/ext_sessions_v6.py --source toolathlon --per-task 3
T="--final --tok c-64k=published/v6.0c/grega-multi-v6.0c-64k.json:C:native --baselines grega_v5.2_64k arek_v9.1_64k ponczek_v2_64k"
code/py.sh code/chatouteval_v6.py --name c-final-dataset04 $T                      # dataset04 test_ood / test_id
code/py.sh code/chatouteval_v6.py --name c-final-exgentic $T \
    --sessions "$GREGA_DATA/chatouteval-exgentic-a6662312/sessions.jsonl"
code/py.sh code/chatouteval_v6.py --name c-final-toolathlon $T \
    --sessions "$GREGA_DATA/chatouteval-toolathlon-61940341/sessions.jsonl"
```

128k: the same with `published/v6.0c/grega-multi-v6.0c-128k.json` and `grega_v5.2_128k arek_v9.1_128k ponczek_128k`.

## How the trainer works

- **Stage 1**: byte-level BPE inside pieces of the stage-1 regex (no piece crosses whitespace), up to
  `vocab - 256 - vocab / 4` tokens.
- **Stage 2** (`superbpe.stage2_filtered`): the stage-2 rows are split with the wider stage-2 regex; each run of
  stage-1 tokens inside one piece becomes a sequence of symbols, a second BPE learns merges over them, and the merges
  become superword candidates, at most 32 bytes. A candidate is kept only if it occurs in rows of at least 10
  different groups (sessions, tasks, servers; Codex grouped by project), so one long session cannot fill the
  vocabulary with its own phrases. Stage 2 fills `vocab / 4` ids.
- While training, a third split at newlines keeps every token on one line (decision 17); the final `tokenizer.json`
  holds the stage-2 regex alone, and the run log checks on a `val` sample that both give the same ids.
- **Special block**: 256 ids at the end, copied from Slayer v9.1 (decision 16).

## Design decisions

The numbers are the ones the code comments cite; decisions the code does not cite are left out, hence the gaps.

2. **llama.cpp changes only for a significant gain.** A patch is easy to write but hard to get merged upstream.
3. **No NFD copies, no extra NFD tokens, no normaliser; `\p{M}` in the letter classes.** NFD is 0.0073% of the
   Polish diacritic letters in the training data, and upstream llama.cpp ignores a normaliser in `tokenizer.json`
   for BPE, so HF and llama.cpp would give different ids. `\p{M}` keeps a decomposed letter inside its word.
   Exception: variant A uses the upstream `raon` pre-type, for which llama.cpp applies NFC itself, so A carries an
   NFC normaliser.
4. **Digits are tested**: groups of 3 from the right (1,110 tokens), groups of 2 (110), single digits (10).
6. **Contamination and hygiene checks at several stages**: 13-word overlap, dead tokens, tokens with a newline
   inside text.
10. **Agent logs are measured and trained on unescaped message bodies**, not on the JSON chat: from
    `{"role": "user", "content": "<body>"}` only `<body>` counts, JSON escapes decoded. Tool definitions are plain
    JSON and form their own domain.
12. **Training mix, in characters**: Polish 25%, English 15%, the other seven languages 10% (equal), code and
    Markdown 20%, agent bodies and tool definitions 30% (tool definitions at their natural proportion, no
    upsampling). The budget is the largest the 18 GB memory cap allows, about 5.15 G characters, where all agent
    bodies fit.
13. **Model reasoning stays out of training.** It is measured as an information-only domain with weight 0.
14. **Decision rule for regex and digit experiments.** A variant that needs a llama.cpp patch wins only with at least
    +3% weighted CPT and no domain worse than -1%; between upstream-compatible variants the higher weighted CPT wins.
15. **Weights of the average are the training-mix shares** (decision 12; reasoning 0), used only for the rule in
    decision 14.
16. **Special block: the whole 256-id block of Slayer v9.1** (`<|eot|>`, `<|bos|>`, `<|pad|>`, `<|im_start|>`,
    `<|im_end|>`, FIM, think, tool-call, tool-result, untrusted markers, then `<|reserved_N|>`), all `special: true`,
    so the team's tokenizers share these markers.
17. **Experiment order and fixed rules.** The stage-2 regex first, at 64k: A = upstream `raon`, B = upstream
    `exaone-moe`, C = our own (needs a llama.cpp patch); stage 1 is the same regex without multi-word runs. Then the
    digit variants. Fixed: superwords are a quarter of the vocabulary, a superword needs at least 10 groups, no token
    crosses a newline.
18. **Code defaults**: baselines pinned by file SHA-256; the `tokenizers` version in every log; a dead token is one the
    encoder never produces even on its own text; a test document sharing any 13-word sequence with `train` is removed
    from the test; digit-group coverage checked after training; llama.cpp compatibility against upstream `0a59041a`.
    Design work reads `train` and `val` only; `test_id` and `test_ood` need `--final`.
