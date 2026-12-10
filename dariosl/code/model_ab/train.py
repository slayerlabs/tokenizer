"""Trening malego modelu z budzetem BAJTOW (nie tokenow): jedna epoka po wszystkich shardach.

Rownosc tekstu miedzy tokenizerami jest z konstrukcji: shardy (ten sam tekst) sa przetwarzane w kolejnosci
zaleznej TYLKO od ziarna; kazdy tokenizer widzi caly zestaw shardow (te same bajty), zmienia sie liczba
tokenow i krokow. Harmonogram LR liczony od postepu (krok / liczba krokow), wiec ma ten sam ksztalt w bajtach.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .bpb import lr_at, shard_order
from .evaluate import evaluate, summarize
from .model import LM, Config


class TokenStream:
    """Ciag tokenow z plikow .bin w zadanej kolejnosci shardow (memmap), losowy dostep po globalnej pozycji."""

    def __init__(self, bins: list[Path]):
        self.maps = [np.memmap(b, dtype=np.uint32, mode="r") for b in bins]
        self.cum = np.concatenate(([0], np.cumsum([len(m) for m in self.maps])))
        self.total = int(self.cum[-1])

    def read(self, pos: int, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.int64)
        filled = 0
        while filled < n:
            k = int(np.searchsorted(self.cum, pos + filled, side="right") - 1)
            off = pos + filled - int(self.cum[k])
            take = min(n - filled, len(self.maps[k]) - off)
            out[filled:filled + take] = self.maps[k][off:off + take]
            filled += take
        return out


def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prepared", required=True, help="katalog z prepare_tokens.py dla tego tokenizera")
    ap.add_argument("--name", required=True, help="etykieta tokenizera w logach")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = wszystkie; >0 pierwsze N w kolejnosci z ziarna")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1792)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--tokens-per-step", type=int, default=131072)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--final-lr-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-points", type=int, default=3, help="ile ewaluacji w trakcie treningu (zakres jak koncowa, chyba ze --eval-bytes-mid > 0)")
    ap.add_argument("--eval-bytes-mid", type=int, default=0)
    ap.add_argument("--eval-bytes-final", type=int, default=0, help="0 = caly odlozony tekst")
    ap.add_argument("--eval-stride", type=int, default=0, help="0 = ctx/2")
    ap.add_argument("--keep-weights", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{out}: DONE, pomijam")
        return
    prepared = Path(a.prepared)
    meta = json.loads((prepared / "meta.json").read_text())
    order = shard_order(list(meta["shards"]), a.seed)
    if a.max_shards:
        order = order[: a.max_shards]
    bytes_consumed = sum(meta["shards"][s]["bytes"] for s in order)
    stream = TokenStream([prepared / "train" / f"{s}.bin" for s in order])
    tps = a.tokens_per_step
    assert tps % a.ctx == 0 and (tps // a.ctx) % 1 == 0
    seqs_per_step = tps // a.ctx
    micro = min(a.micro_bs, seqs_per_step)
    assert seqs_per_step % micro == 0, "tokens-per-step / ctx musi byc wielokrotnoscia micro-bs"
    steps = (stream.total - 1) // tps
    dropped_tail = stream.total - steps * tps
    device = pick_device(a.device)
    use_bf16 = device == "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = Config(vocab=meta["vocab"], d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff, ctx=a.ctx)
    model = LM(cfg).to(device)
    n_body, n_total = model.n_params()
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith("emb.")]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and not n.startswith("emb."))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))
    loss_fn = torch.compile(model.loss_sum) if (a.compile and device == "cuda") else model.loss_sum
    amp = torch.bfloat16 if use_bf16 else None

    step0 = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location=device)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step0 = st["step"]
        print(f"wznowienie od kroku {step0}")

    log = open(out / "train_log.jsonl", "a")
    def emit(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n"); log.flush()

    avg_bytes_per_tok = bytes_consumed / stream.total
    stride = a.eval_stride or None
    mid_steps = {int(steps * (k + 1) / (a.eval_points + 1)) for k in range(a.eval_points)}
    evals = []
    if step0 == 0:
        pd, _ = evaluate(model, prepared, a.ctx, device, amp, stride, a.eval_bytes_mid)
        evals.append({"step": 0, "progress": 0.0, **summarize(pd)}); emit({"eval": evals[-1]})

    emit({"start": {"name": a.name, "seed": a.seed, "steps": steps, "tokens_total": stream.total, "bytes_consumed": bytes_consumed,
                    "n_params_body": n_body, "n_params_total": n_total, "device": device, "tokens_per_step": tps,
                    "dropped_tail_tokens": dropped_tail, "shards": len(order),
                    "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "micro_bs": micro}})
    t0 = time.time(); t_last = t0; step_last = step0
    model.train()
    stop_file = os.environ.get("E005_STOP_FILE", "")
    for step in range(step0, steps):
        if stop_file and step % 5 == 0 and os.path.exists(stop_file):  # straznik kosztu/koordynator: zapisz stan i wyjdz
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck.with_suffix(".tmp"))
            os.replace(ck.with_suffix(".tmp"), ck)
            emit({"stopped": {"step": step, "reason": "STOP file"}})
            print(f"STOP: zapisano ckpt na kroku {step}")
            raise SystemExit(3)
        progress = step / steps
        lr = lr_at(progress, a.lr, a.warmup_frac, a.final_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        buf = stream.read(step * tps, tps + 1)
        x_all = torch.from_numpy(buf[:-1]).view(seqs_per_step, a.ctx)
        y_all = torch.from_numpy(buf[1:]).view(seqs_per_step, a.ctx)
        loss_acc = 0.0
        for i in range(0, seqs_per_step, micro):
            x, y = x_all[i:i + micro].to(device), y_all[i:i + micro].to(device)
            if amp is not None:
                with torch.autocast(device_type="cuda", dtype=amp):
                    ls = loss_fn(x, y)
            else:
                ls = loss_fn(x, y)
            (ls / tps).backward()
            loss_acc += float(ls.detach())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step(); opt.zero_grad(set_to_none=True)
        loss = loss_acc / tps
        if step % a.log_every == 0 or step == steps - 1:
            now = time.time()
            emit({"step": step, "progress": round(progress, 4), "loss_nats_tok": loss, "train_bpb_est": loss / math.log(2) / avg_bytes_per_tok,
                  "lr": lr, "grad_norm": float(gn), "tok_s": (step + 1 - step_last) * tps / max(1e-9, now - t_last),
                  "elapsed_s": round(now - t0, 1)})
            t_last = now; step_last = step + 1
        if (step + 1) in mid_steps:
            pd, _ = evaluate(model, prepared, a.ctx, device, amp, stride, a.eval_bytes_mid)
            evals.append({"step": step + 1, "progress": (step + 1) / steps, **summarize(pd)}); emit({"eval": evals[-1]})
        if a.ckpt_every and (step + 1) % a.ckpt_every == 0 and step + 1 < steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ck.with_suffix(".tmp"))
            os.replace(ck.with_suffix(".tmp"), ck)

    train_seconds = time.time() - t0
    pd, per_doc = evaluate(model, prepared, a.ctx, device, amp, stride, a.eval_bytes_final or None)
    summ = summarize(pd)
    evals.append({"step": steps, "progress": 1.0, **summ})
    with open(out / "per_doc.jsonl", "w") as f:
        for r in per_doc:
            f.write(json.dumps(r) + "\n")
    consumed = [{"shard": s, "bytes": meta["shards"][s]["bytes"]} for s in order]
    results = {
        "name": a.name, "seed": a.seed, "tokenizer_sha256": meta["tokenizer_sha256"], "vocab": meta["vocab"],
        "config": cfg.as_dict(), "n_params_body": n_body, "n_params_total": n_total,
        "args": vars(a), "device": device, "torch": torch.__version__, "python": platform.python_version(),
        "git": git_sha(), "steps": steps, "tokens_per_step": tps, "tokens_total": stream.total,
        "dropped_tail_tokens": dropped_tail, "bytes_consumed": bytes_consumed,
        "bytes_consumed_sha256": hashlib.sha256(json.dumps(consumed).encode()).hexdigest(),
        "consumed": consumed, "bytes_per_token_train": avg_bytes_per_tok,
        "train_seconds": train_seconds, "tokens_per_second": (steps - step0) * tps / max(1e-9, train_seconds),
        "eval_curve": evals, "eval_per_domain": pd, **summ,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    if a.keep_weights:
        torch.save({"model": model.state_dict(), "config": cfg.as_dict()}, out / "final.pt")
    if ck.exists():
        ck.unlink()
    (out / "DONE").write_text("ok\n")
    print(json.dumps({"name": a.name, "seed": a.seed, "steps": steps, **summ}))


if __name__ == "__main__":
    main()
