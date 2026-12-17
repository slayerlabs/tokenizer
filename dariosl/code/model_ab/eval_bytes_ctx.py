"""Ewaluacja czulosci: ten sam model oceniany z kontekstem o TEJ SAMEJ dlugosci w BAJTACH (nie w tokenach).

Kontekst w tokenach (glowny wariant treningu) daje lepszemu kompresorowi wiecej tekstu w oknie. Tu przycinamy
okno ewaluacji tak, by kazdy tokenizer widzial ok. `--ctx-bytes` bajtow kontekstu: ctx_tokenow = ctx_bytes /
(sredni B/tok treningu danego tokenizera), nie wiecej niz kontekst treningowy. Wymaga `final.pt` (`--keep-weights`).
Wynik: <run>/eval_bytes_ctx.json (BPB per domena i wazone).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .evaluate import evaluate, summarize
from .model import LM, Config
from .train import pick_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="katalog przebiegu (results.json + final.pt)")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--ctx-bytes", type=int, default=6144)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    run = Path(a.run)
    res = json.loads((run / "results.json").read_text())
    device = pick_device(a.device)
    st = torch.load(run / "final.pt", map_location=device)
    cfg = Config(**st["config"])
    model = LM(cfg).to(device)
    model.load_state_dict(st["model"])
    ctx = max(16, min(cfg.ctx, int(a.ctx_bytes / res["bytes_per_token_train"])))
    amp = torch.bfloat16 if device == "cuda" else None
    pd, _ = evaluate(model, Path(a.prepared), ctx, device, amp, None, None)
    out = {"ctx_bytes_target": a.ctx_bytes, "ctx_tokens": ctx, "bytes_per_token_train": res["bytes_per_token_train"], **summarize(pd)}
    (run / "eval_bytes_ctx.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
