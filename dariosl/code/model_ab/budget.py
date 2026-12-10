"""Szacunek obliczen E-005 (czysty Python): parametry, FLOPs, tokeny z budzetu bajtow.

Konwencja jak `family_cost.py`: FLOPs na token (trening) = 6 x (cialo + macierz wyjsciowa) + czlon uwagi.
Macierz wyjsciowa (tied) liczy sie do FLOPs (logity: 6 x d x V na token), choc odczyt embeddingu nie.
"""

from __future__ import annotations

from dataclasses import dataclass

# Proporcje bajtowe mieszanki (jak trening tokenizera): PL 35 / EN 28 / kod 25 / agent 7 / math 5.
MIX = {"pl": 35.0, "en": 28.0, "code": 25.0, "agent": 7.0, "math": 5.0}


@dataclass(frozen=True)
class ModelShape:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1792  # SwiGLU: 3 macierze d x d_ff
    vocab: int = 65_536
    ctx: int = 2048

    def body_params(self) -> int:
        attn = 4 * self.d_model**2  # q, k, v, o bez biasow, MHA
        mlp = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model
        return self.n_layers * (attn + mlp + norms) + self.d_model  # + koncowy RMSNorm

    def embed_params(self) -> int:
        return self.vocab * self.d_model  # tied: jedna macierz

    def total_params(self) -> int:
        return self.body_params() + self.embed_params()

    def train_flops_per_token(self, with_attention: bool = True) -> float:
        """6 x (cialo + logity) + 12 x L x d x ctx (uwaga, bez korekty na maske przyczynowa)."""
        base = 6.0 * (self.body_params() + self.embed_params())
        attn = 12.0 * self.n_layers * self.d_model * self.ctx if with_attention else 0.0
        return base + attn


def tokens_per_byte(bpt: dict[str, float], mix: dict[str, float] = MIX) -> float:
    """Tokeny na bajt mieszanki = suma udzialow bajtowych / (B/tok domeny). Srednia harmoniczna B/tok."""
    tot = sum(mix.values())
    return sum((w / tot) / bpt[d] for d, w in mix.items())


def mix_bytes_per_token(bpt: dict[str, float], mix: dict[str, float] = MIX) -> float:
    return 1.0 / tokens_per_byte(bpt, mix)


def run_tokens(budget_bytes: float, bpt: dict[str, float]) -> float:
    return budget_bytes * tokens_per_byte(bpt)


def run_flops(shape: ModelShape, budget_bytes: float, bpt: dict[str, float], with_attention: bool = True) -> float:
    return shape.train_flops_per_token(with_attention) * run_tokens(budget_bytes, bpt)


def hours_on_gpu(flops: float, peak_bf16_tflops: float, mfu: float) -> float:
    return flops / (peak_bf16_tflops * 1e12 * mfu) / 3600.0


def queue_schedule(durations: list[float], n: int, start_loads: list[float] | None = None) -> tuple[float, list[list[tuple[int, float, float]]]]:
    """Kolejka zadan na n kartach: zadania w KOLEJNOSCI listy, kazde bierze pierwsza wolna karta (tak dziala `worker` w run_all.sh).

    Zwraca (czas calosci, per karta lista (indeks zadania, start, koniec)). `start_loads` = czas, od ktorego karty sa wolne."""
    import heapq

    free = [(start_loads[i] if start_loads else 0.0, i) for i in range(n)]
    heapq.heapify(free)
    plan: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
    for j, d in enumerate(durations):
        t, i = heapq.heappop(free)
        plan[i].append((j, t, t + d))
        heapq.heappush(free, (t + d, i))
    return max(t for t, _ in free), plan
