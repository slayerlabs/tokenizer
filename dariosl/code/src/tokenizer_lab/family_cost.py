"""Koszt rozmiaru slownika w calej rodzinie modeli (od 135M do ~120B).

Pytanie: czy jeden tokenizer (np. 64k albo 128k) ma sens dla malych modeli
draft, docelowego ~4.2B i duzych modeli-nauczycieli.

Zalozenia (wszystkie jawne, patrz docs/rodzina-modeli.md):
  * Parametry embeddingow: V * d_model (tied: jedna macierz wspolna dla wejscia
    i wyjscia), untied: 2 * V * d_model.
  * FLOPs na token w przod: 2 * N_cialo + 2 * d_model * V. Pierwszy skladnik to
    wszystkie wagi poza embeddingami (lookup wejsciowy nie kosztuje FLOPs), drugi
    to warstwa wyjsciowa (logity). Pomijamy czlon uwagi zalezny od dlugosci
    kontekstu (to zanizy koszt ciala, czyli UWYPUKLA udzial logitow).
  * Trening to ok. 3x przejscie w przod (6N zamiast 2N), wiec UDZIAL logitow w
    FLOPs jest taki sam dla 2N i 6N. Zmienia sie tylko skala.
  * Koszt na bajt tekstu = FLOPs na token / (bajty na token). Krzywa B/tok(V) jest
    ARGUMENTEM; domyslna jest SYNTETYCZNA (+3% B/tok na kazde podwojenie slownika)
    i to jest zalozenie do zmierzenia, nie wynik pomiaru.
  * Nie liczymy: jakosci modelu, KV-cache, jakosci rzadkich tokenow (rzadziej
    widziane wiersze embeddingow), kosztu optymalizatora.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

HF = "https://huggingface.co/{}/resolve/main/config.json"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    d_model: int
    n_layers: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    native_vocab: int
    hf_tied: bool
    source: str  # repo HF albo "[niezweryfikowane] ..."

    @property
    def url(self) -> str:
        return HF.format(self.source) if "/" in self.source and " " not in self.source else self.source

    @property
    def verified(self) -> bool:
        return "niezweryfikowane" not in self.source


def body_params(m: ModelSpec) -> int:
    """Parametry bez embeddingow: uwaga (Q,K,V,O) + MLP SwiGLU (3 macierze) + RMSNorm."""
    d = m.d_model
    q = d * m.n_heads * m.head_dim
    kv = 2 * d * m.n_kv_heads * m.head_dim
    o = m.n_heads * m.head_dim * d
    mlp = 3 * d * m.d_ff
    per_layer = q + kv + o + mlp + 2 * d
    return m.n_layers * per_layer + d


def embed_params(d_model: int, vocab: int, tied: bool) -> int:
    return vocab * d_model * (1 if tied else 2)


def total_params(body: int, d_model: int, vocab: int, tied: bool) -> int:
    return body + embed_params(d_model, vocab, tied)


def embed_share(body: int, d_model: int, vocab: int, tied: bool) -> float:
    e = embed_params(d_model, vocab, tied)
    return e / (body + e)


def flops_per_token(body: int, d_model: int, vocab: int) -> float:
    """Przejscie w przod: 2 * N_cialo + 2 * d * V (logity)."""
    return 2.0 * body + 2.0 * d_model * vocab


def logit_flops_share(body: int, d_model: int, vocab: int) -> float:
    return (2.0 * d_model * vocab) / flops_per_token(body, d_model, vocab)


def logits_memory_gib(tokens_per_batch: int, vocab: int, bytes_per_value: int = 4) -> float:
    """Pamiec tensora logitow (tokeny x V), domyslnie fp32."""
    return tokens_per_batch * vocab * bytes_per_value / 2**30


# ---------------------------------------------------------------- krzywa B/tok

def synthetic_bpt(vocab: int, base_vocab: int = 64_000, base_bpt: float = 4.0,
                  gain_per_doubling: float = 0.03) -> float:
    """SYNTETYCZNA krzywa: +gain przy kazdym podwojeniu slownika. Do zmierzenia."""
    return base_bpt * (1.0 + gain_per_doubling) ** math.log2(vocab / base_vocab)


def parse_bpt_curve(spec: str):
    """'32000:3.7,64000:4.1,128000:4.4' -> funkcja V -> B/tok (interpolacja po log2 V,
    poza zakresem ekstrapolacja liniowa z najblizszego odcinka)."""
    pts = sorted((float(v), float(b)) for v, b in (p.split(":") for p in spec.split(",")))
    if len(pts) < 2:
        raise ValueError("krzywa potrzebuje co najmniej 2 punktow V:B/tok")
    xs = [math.log2(v) for v, _ in pts]
    ys = [b for _, b in pts]

    def f(vocab: int) -> float:
        x = math.log2(vocab)
        i = max(1, min(len(xs) - 1, next((k for k, xv in enumerate(xs) if xv >= x), len(xs) - 1)))
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    return f


def relative_cost_per_byte(body: int, d_model: int, vocab: int, base_vocab: int, bpt) -> float:
    """(FLOPs/tok / B/tok) wzgledem slownika bazowego. <1 = wiekszy slownik sie oplaca."""
    c = flops_per_token(body, d_model, vocab) / bpt(vocab)
    c0 = flops_per_token(body, d_model, base_vocab) / bpt(base_vocab)
    return c / c0


def breakeven_gain(body: int, d_model: int, vocab: int, base_vocab: int) -> float:
    """Minimalny przyrost B/tok na podwojenie slownika, przy ktorym V sie splaca
    (koszt na bajt rowny bazowemu). Ujemny/zero = splaca sie zawsze (V < baza)."""
    r = flops_per_token(body, d_model, vocab) / flops_per_token(body, d_model, base_vocab)
    doublings = math.log2(vocab / base_vocab)
    return r ** (1.0 / doublings) - 1.0


# ---------------------------------------------------------------------- modele
# d_model, warstwy, d_ff, glowy, glowy KV, head_dim, vocab, tied: z config.json (URL w docs).
# head_dim = hidden_size / num_attention_heads, gdy config go nie podaje.

def _s(name, d, L, ff, h, kv, hd, v, tied, src):
    return ModelSpec(name, d, L, ff, h, kv, hd, v, tied, src)


MODELS: list[ModelSpec] = [
    _s("SmolLM2-135M", 576, 30, 1536, 9, 3, 64, 49152, True, "HuggingFaceTB/SmolLM2-135M"),
    _s("Qwen2.5-0.5B", 896, 24, 4864, 14, 2, 64, 151936, True, "Qwen/Qwen2.5-0.5B"),
    _s("SmolLM2-360M", 960, 32, 2560, 15, 5, 64, 49152, True, "HuggingFaceTB/SmolLM2-360M"),
    _s("Llama-3.2-1B", 2048, 16, 8192, 32, 8, 64, 128256, True, "unsloth/Llama-3.2-1B"),
    _s("Qwen2.5-1.5B", 1536, 28, 8960, 12, 2, 128, 151936, True, "Qwen/Qwen2.5-1.5B"),
    _s("SmolLM2-1.7B", 2048, 24, 8192, 32, 32, 64, 49152, True, "HuggingFaceTB/SmolLM2-1.7B"),
    _s("Qwen2.5-3B", 2048, 36, 11008, 16, 2, 128, 151936, True, "Qwen/Qwen2.5-3B"),
    _s("Qwen3-4B", 2560, 36, 9728, 32, 8, 128, 151936, True, "Qwen/Qwen3-4B"),
    _s("HIPOTEZA-4.2B", 3072, 36, 9216, 24, 8, 128, 64000, True,
       "[niezweryfikowane] wymiary dobrane przez autora narzedzia ~4.2B, nie istniejacy model"),
    _s("Qwen2.5-7B", 3584, 28, 18944, 28, 4, 128, 152064, False, "Qwen/Qwen2.5-7B"),
    _s("Llama-3-8B", 4096, 32, 14336, 32, 8, 128, 128256, False, "NousResearch/Meta-Llama-3-8B"),
    _s("Qwen2.5-14B", 5120, 48, 13824, 40, 8, 128, 152064, False, "Qwen/Qwen2.5-14B"),
    _s("Qwen2.5-32B", 5120, 64, 27648, 40, 8, 128, 152064, False, "Qwen/Qwen2.5-32B"),
    _s("Llama-3-70B", 8192, 80, 28672, 64, 8, 128, 128256, False, "NousResearch/Meta-Llama-3-70B"),
    _s("Qwen2.5-72B", 8192, 80, 29568, 64, 8, 128, 152064, False, "Qwen/Qwen2.5-72B"),
    _s("HIPOTEZA-120B-gestki", 10240, 108, 28672, 80, 8, 128, 64000, False,
       "[niezweryfikowane] gesty model ~120B dobrany przez autora; prawdziwy gpt-oss-120b jest MoE"),
]
BY_NAME = {m.name: m for m in MODELS}

DEFAULT_VOCABS = [32_000, 48_000, 64_000, 100_000, 128_000, 152_000, 256_000]
DEFAULT_GRID = ["SmolLM2-135M", "Qwen2.5-0.5B", "Llama-3.2-1B", "HIPOTEZA-4.2B",
                "Llama-3-8B", "Qwen2.5-72B", "HIPOTEZA-120B-gestki"]


def _fmt_params(n: float) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def render(models, vocabs, base_vocab, bpt, tokens_per_batch) -> str:
    out: list[str] = []
    hdr = "| model | " + " | ".join(f"{v // 1000}k" for v in vocabs) + " |"
    sep = "|---|" + "---:|" * len(vocabs)

    def table(title, cell):
        out.append(f"\n### {title}\n")
        out.append(hdr)
        out.append(sep)
        for m in models:
            body = body_params(m)
            out.append(f"| {m.name} (cialo {_fmt_params(body)}, d={m.d_model}) | "
                       + " | ".join(cell(m, body, v) for v in vocabs) + " |")

    table("Parametry embeddingow tied (V x d); untied = dwa razy tyle",
          lambda m, b, v: _fmt_params(embed_params(m.d_model, v, True)))
    table("Udzial embeddingow w calkowitych parametrach, tied",
          lambda m, b, v: f"{100 * embed_share(b, m.d_model, v, True):.1f}%")
    table("Udzial embeddingow w calkowitych parametrach, untied",
          lambda m, b, v: f"{100 * embed_share(b, m.d_model, v, False):.1f}%")
    table("Udzial warstwy wyjsciowej (logity) w FLOPs na token",
          lambda m, b, v: f"{100 * logit_flops_share(b, m.d_model, v):.1f}%")
    table(f"Koszt FLOPs na BAJT wzgledem {base_vocab // 1000}k (<1.00 = oplaca sie; "
          "krzywa B/tok z argumentu)",
          lambda m, b, v: f"{relative_cost_per_byte(b, m.d_model, v, base_vocab, bpt):.3f}")
    table(f"Minimalny przyrost B/tok na podwojenie slownika, zeby V splacil sie wzgledem {base_vocab // 1000}k",
          lambda m, b, v: ("-" if v <= base_vocab else f"{100 * breakeven_gain(b, m.d_model, v, base_vocab):.1f}%"))
    out.append(f"\n### Pamiec logitow (fp32) dla {tokens_per_batch} tokenow w mikrobatchu, GiB "
               "(nie zalezy od modelu)\n")
    out.append("| | " + " | ".join(f"{v // 1000}k" for v in vocabs) + " |")
    out.append(sep)
    out.append("| GiB | " + " | ".join(f"{logits_memory_gib(tokens_per_batch, v):.2f}" for v in vocabs) + " |")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="tokenizer-family-cost", description=__doc__.split("\n")[0])
    ap.add_argument("--vocabs", default=",".join(map(str, DEFAULT_VOCABS)))
    ap.add_argument("--models", default=",".join(DEFAULT_GRID),
                    help="nazwy po przecinku albo 'all'; --list pokazuje dostepne")
    ap.add_argument("--base-vocab", type=int, default=64_000)
    ap.add_argument("--bpt", default=None,
                    help="zmierzona krzywa 'V:B/tok,V:B/tok,...'; domyslnie SYNTETYCZNA")
    ap.add_argument("--gain", type=float, default=0.03,
                    help="syntetyczny przyrost B/tok na podwojenie slownika (zalozenie)")
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)

    if a.list:
        for m in MODELS:
            print(f"{m.name}\td={m.d_model}\tL={m.n_layers}\tcialo={_fmt_params(body_params(m))}\t{m.url}")
        return
    names = [m.name for m in MODELS] if a.models == "all" else a.models.split(",")
    models = [BY_NAME[n] for n in names]
    vocabs = [int(v) for v in a.vocabs.split(",")]
    if a.bpt:
        bpt, label = parse_bpt_curve(a.bpt), f"ZMIERZONA krzywa B/tok: {a.bpt}"
    else:
        bpt = lambda v: synthetic_bpt(v, a.base_vocab, 4.0, a.gain)  # noqa: E731
        label = (f"SYNTETYCZNA krzywa B/tok: +{100 * a.gain:.0f}% na podwojenie slownika "
                 "(ZALOZENIE, do zmierzenia)")
    print(label)
    print(render(models, vocabs, a.base_vocab, bpt, a.batch_tokens))


if __name__ == "__main__":
    main()
