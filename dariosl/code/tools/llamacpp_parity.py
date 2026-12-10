"""Parity of HF `tokenizers` ids vs stock llama.cpp `llama-tokenize` ids on a text corpus.

Usage:
  python llamacpp_parity.py --llama-tokenize PATH/llama-tokenize --tokenizer TOKENIZER_JSON \
      --gguf MODEL.gguf --corpus-dir DIR_WITH_NNNN.txt --corpus-json corpus.json [--out result.json]

corpus.json: list of [category, text] pairs; DIR_WITH_NNNN.txt holds the same texts as 0000.txt, 0001.txt, ...
(each text written to a file so that llama-tokenize reads bytes untouched).
GGUF must be converted from the tokenizer with the matching `tokenizer.ggml.pre` preset
(superbpe for the main pair, seed-coder for the -ns pair). Stock llama.cpp, no patches.
"""
import argparse, ast, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--llama-tokenize", required=True)
ap.add_argument("--tokenizer", required=True, help="tokenizer.json")
ap.add_argument("--gguf", required=True)
ap.add_argument("--corpus-dir", required=True)
ap.add_argument("--corpus-json", required=True)
ap.add_argument("--out")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

corpus = json.load(open(a.corpus_json))
hf = Tokenizer.from_file(a.tokenizer)

def llama(i):
    r = subprocess.run([a.llama_tokenize, "-m", a.gguf, "-f", f"{a.corpus_dir}/{i:04d}.txt", "--ids",
                        "--no-bos", "--no-escape", "--log-disable"], capture_output=True, text=True)
    try:
        return ast.literal_eval(r.stdout.strip())
    except Exception:
        return ("ERR", r.stdout[:200], r.stderr[:300])

H = [hf.encode(t, add_special_tokens=False).ids for _, t in corpus]
with ThreadPoolExecutor(a.workers) as ex:
    L = list(ex.map(llama, range(len(corpus))))
ok = err = 0
mism = []
cats = {}
for i, (h, l) in enumerate(zip(H, L)):
    c = corpus[i][0]
    cats.setdefault(c, [0, 0])[1] += 1
    if isinstance(l, tuple):
        err += 1
        mism.append((i, "ERR", l))
        continue
    if h == l:
        ok += 1
        cats[c][0] += 1
        continue
    m = next((k for k in range(min(len(h), len(l))) if h[k] != l[k]), min(len(h), len(l)))
    mism.append((i, m, h[max(0, m - 2):m + 4], l[max(0, m - 2):m + 4]))
print(f"parity {ok}/{len(corpus)} (errors {err})")
if a.out:
    json.dump(dict(ok=ok, N=len(corpus), err=err, mism=mism, cats=cats), open(a.out, "w"), ensure_ascii=False)
