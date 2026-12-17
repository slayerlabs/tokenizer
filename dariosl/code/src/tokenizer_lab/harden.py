"""Utwardzenie tokenizera przeciw wstrzykiwaniu tokenow specjalnych (d4).

Fakty (tokenizers 0.23.x): flaga `encode_special_tokens` NIE jest serializowana do
tokenizer.json (po zapisie i wczytaniu wraca False). Dlatego:
  * dla `transformers` utrwalamy polityke w `tokenizer_config.json`
    (`split_special_tokens: true`), a tokenizer.json kopiujemy bez zmian (te same ID);
  * dla surowego `tokenizers` konsument MUSI sam ustawic `tok.encode_special_tokens = True`
    dla tekstu nieufnego; plik `special_tokens_policy.json` to dokumentuje i jest
    znacznikiem dla bramki c.
Prawdziwe tokeny specjalne wstawia sie po ID (np. `tok.token_to_id("<|im_start|>")`),
nie przez tekst.

Uzycie: python -m tokenizer_lab.harden <katalog_we> <katalog_wy>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from tokenizers import Tokenizer

POLICY_FILE = "special_tokens_policy.json"
CONFIG_FILE = "tokenizer_config.json"


def is_hardened(directory: Path) -> bool:
    """Czy obok tokenizer.json lezy utrwalona polityka bezpiecznego kodowania."""
    cfg = directory / CONFIG_FILE
    pol = directory / POLICY_FILE
    try:
        return (
            json.loads(cfg.read_text(encoding="utf-8")).get("split_special_tokens") is True
            and json.loads(pol.read_text(encoding="utf-8")).get("split_special_tokens") is True
        )
    except (OSError, ValueError):
        return False


def harden(src: Path, dst: Path) -> dict:
    src_tok = src / "tokenizer.json"
    if not src_tok.is_file():
        raise FileNotFoundError(src_tok)
    if dst.resolve() == src.resolve():
        raise ValueError("katalog wyjsciowy musi byc inny niz wejsciowy")
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    tok = Tokenizer.from_file(str(src_tok))
    specials = {i: t.content for i, t in tok.get_added_tokens_decoder().items() if t.special}
    cfg_path = dst / CONFIG_FILE
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cfg["split_special_tokens"] = True
    cfg.setdefault("tokenizer_class", "PreTrainedTokenizerFast")
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    policy = {
        "split_special_tokens": True,
        "special_tokens": len(specials),
        "note": (
            "tokenizers nie serializuje encode_special_tokens: dla surowego Tokenizer ustaw "
            "tok.encode_special_tokens = True przy kodowaniu tekstu nieufnego; "
            "tokeny specjalne wstawiaj po ID (token_to_id), nie przez tekst."
        ),
    }
    (dst / POLICY_FILE).write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return policy


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Utwardz tokenizer przeciw wstrzyknieciu tokenow specjalnych.")
    p.add_argument("src", type=Path, help="katalog z tokenizer.json")
    p.add_argument("dst", type=Path, help="katalog wyjsciowy (kopia)")
    a = p.parse_args(argv)
    pol = harden(a.src, a.dst)
    print(f"utwardzono {a.src} -> {a.dst} ({pol['special_tokens']} tokenow specjalnych)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
