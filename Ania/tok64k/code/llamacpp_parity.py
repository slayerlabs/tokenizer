"""Does llama.cpp split text exactly like tokenizer.json? (GGUF export = what LM Studio and llama.cpp users get)

1. vocab-only GGUF via llama.cpp's convert_hf_to_gguf.py (Qwen2 skeleton config), with tokenizer.ggml.pre forced
   to the pre-type given (our tokenizers are new, so llama.cpp has no chkhsh for them yet: upstream that is one line);
2. llama-tokenize on bench docs and fuzz strings vs HF `tokenizers` (special-token strings not parsed in both).
NFC: llama.cpp ignores the HF normalizer, so the text is NFC-normalized first and NFD input is reported separately.

usage: python llamacpp_parity.py <tokenizer.json> <pre-type> [n_docs=300]
"""
import json, random, subprocess, sys, tempfile, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA = ROOT / "tools" / "llama.cpp"
sys.path.insert(0, str(LLAMA))
sys.path.insert(0, str(LLAMA / "gguf-py"))


def build_gguf(tok_path, pre, work):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(tok_path))
    d = work / "model"
    d.mkdir()
    (d / "tokenizer.json").write_text(Path(tok_path).read_text(encoding="utf-8"), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({  # unk null: Qwen2Tokenizer would add <|endoftext|>
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": None, "unk_token": None, "eos_token": "<|eot|>",
        "pad_token": "<|pad|>", "add_bos_token": False, "model_max_length": 131072}))
    (d / "config.json").write_text(json.dumps({
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": tk.get_vocab_size(),
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "tie_word_embeddings": True,
        "torch_dtype": "bfloat16"}))
    import convert_hf_to_gguf as C
    from conversion import base
    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: pre
    out = work / "vocab.gguf"
    sys.argv = ["convert", str(d), "--vocab-only", "--outfile", str(out)]
    C.main()
    return out


def llama_ids(gguf, text, work):
    f = work / "in.txt"
    f.write_bytes(text.encode())
    r = subprocess.run([str(LLAMA / "build/bin/llama-tokenize"), "-m", str(gguf), "-f", str(f), "--ids", "--no-bos",
                        "--no-escape", "--log-disable"], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("[")]
    return json.loads(line[-1]) if line else None


def main():
    from tokenizers import Tokenizer
    tok_path, pre = Path(sys.argv[1]), sys.argv[2]
    n_docs = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    tk = Tokenizer.from_file(str(tok_path))
    tk.encode_special_tokens = True
    rng = random.Random(7)
    texts = []
    for f in sorted((ROOT / "bench" / "data").glob("*.txt")):
        docs = [d for d in f.read_text(encoding="utf-8").split("\x00\n") if d.strip()]
        texts += [(f.stem, d[:20000]) for d in rng.sample(docs, min(len(docs), max(5, n_docs // 16)))]
    alphabet = "aąbcćdeęfghijklłmnńoóprsśtuwyzźżAĄĘŁŃÓŚŹŻ0123456789 \n\t\r{}[]()\"':,.;<>/\\_-=+*&^%$#@!?`~|😀🚀ß€"
    texts += [("fuzz", "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 200)))) for _ in range(200)]
    texts += [("special", "<|im_start|>user\n<tool_call>{\"name\": \"x\"}</tool_call><|eot|>")]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        gguf = build_gguf(tok_path, pre, work)
        res = {"tokenizer": str(tok_path), "pre": pre, "checked": 0, "mismatch": 0, "by_set": {}, "examples": []}
        for name, t in texts:
            t = unicodedata.normalize("NFC", t)
            hf = tk.encode(t, add_special_tokens=False).ids
            ll = llama_ids(gguf, t, work)
            ok = ll == hf
            s = res["by_set"].setdefault(name, [0, 0])
            s[0] += 1
            s[1] += 0 if ok else 1
            res["checked"] += 1
            res["mismatch"] += 0 if ok else 1
            if not ok and len(res["examples"]) < 5:
                k = next((i for i, (a, b) in enumerate(zip(hf, ll or [])) if a != b), min(len(hf), len(ll or [])))
                res["examples"].append({"set": name, "text": t[max(0, k * 3 - 60):k * 3 + 60], "hf": hf[k:k + 8],
                                        "llama": (ll or [])[k:k + 8]})
        nfd = unicodedata.normalize("NFD", "Zażółć gęślą jaźń. Źdźbło trawy, łódź i ćma.")
        res["nfd_tokens_hf"] = len(tk.encode(nfd, add_special_tokens=False).ids)
        res["nfd_tokens_llama"] = len(llama_ids(gguf, nfd, work) or [])
        res["nfc_tokens"] = len(tk.encode(unicodedata.normalize("NFC", nfd), add_special_tokens=False).ids)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
