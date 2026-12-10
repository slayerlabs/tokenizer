"""Wspolne narzedzia testow: maly korpus i wczytanie skryptow lekcji."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_lesson(filename: str):
    """Skrypty lekcji zaczynaja sie od cyfry, wiec importujemy je po sciezce."""
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), ROOT / "lekcje" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_corpus(n_lines: int = 600, seed: int = 0) -> str:
    """Maly sztuczny korpus: polski z ogonkami, angielski, kod i tekst agentowy."""
    rng = random.Random(seed)
    pl = ["zażółć", "gęślą", "jaźń", "łódź", "szkoła", "dziecko", "mówić", "świat", "żółw", "mąka"]
    en = ["the", "model", "token", "language", "learning", "small", "vocabulary", "cost"]
    code = ["def f(x):", "    return x + 1", "for i in range(10):", "print('ok')", "# =========="]
    agent = ['{"tool": "search", "query": "tokenizer"}', "<|im_start|>assistant", "<|im_end|>"]
    lines = []
    for _ in range(n_lines):
        r = rng.random()
        if r < 0.45:
            lines.append(" ".join(rng.choice(pl) for _ in range(rng.randint(4, 10))))
        elif r < 0.75:
            lines.append(" ".join(rng.choice(en) for _ in range(rng.randint(4, 10))))
        elif r < 0.9:
            lines.append(rng.choice(code))
        else:
            lines.append(rng.choice(agent))
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="session")
def corpus_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("korpus") / "korpus.txt"
    path.write_text(make_corpus(), encoding="utf-8")
    return path
