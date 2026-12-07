"""Mini-model for comparing tokenizers: same text (bytes), same architecture, one epoch, bits per byte per domain.

Decoder-only transformer (RMSNorm, RoPE, SwiGLU, SDPA attention, tied embeddings). Only the tokenizer changes.
BPB = sum of next-token NLL (nats) / ln 2 / UTF-8 bytes of the validation text; document separators are not
scored, so every tokenizer is judged on exactly the same bytes.

usage (one GPU): python train_mini.py --data data/arek_v8 --seed 0 --out runs/arek_v8_s0
smoke (CPU):     python train_mini.py --data data/x --seed 0 --out runs/x --d 128 --layers 2 --max-steps 20 --device cpu
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.gate, self.down = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).unbind(2)
        q, k, v = rope(q, cos, sin).transpose(1, 2), rope(k, cos, sin).transpose(1, 2), v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, D)
        x = x + self.o(a)
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LM(nn.Module):
    def __init__(self, vocab, d, layers, heads, ctx):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, int(8 * d / 3 / 64 + 1) * 64) for _ in range(layers))
        self.norm = RMSNorm(d)
        hd = d // heads
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.outer(torch.arange(ctx).float(), inv)
        self.register_buffer("cos", ang.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", ang.sin()[None, :, None, :], persistent=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        for n, p in self.named_parameters():
            if p.dim() == 2 and n != "emb.weight":
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * layers) if n.endswith(("o.weight", "down.weight")) else 0.02)

    def forward(self, idx):
        L = idx.shape[1]
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos[:, :L], self.sin[:, :L])
        return self.norm(x) @ self.emb.weight.T


def load(path, dtype):
    return np.memmap(path, dtype=dtype, mode="r")


@torch.no_grad()
def evaluate(model, data_dir, meta, ctx, device, amp):
    model.eval()
    out = {}
    sep = meta["sep"]
    for g, info in meta["val"].items():
        arr = torch.from_numpy(load(data_dir / f"val_{g}.bin", meta["dtype"]).astype(np.int64))
        nll, n = 0.0, 0
        # non-overlapping windows; the first token of every window has no context, as in a stream
        for s in range(0, len(arr) - 1, ctx * 16):
            chunk = arr[s:s + ctx * 16 + 1]
            m = (len(chunk) - 1) // ctx
            if m == 0:
                x, y = chunk[:-1][None], chunk[1:][None]
            else:
                x, y = chunk[:m * ctx].view(m, ctx), chunk[1:m * ctx + 1].view(m, ctx)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            lp = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1), reduction="none")
            keep = (y.view(-1) != sep) & (x.view(-1) != sep)
            nll += lp[keep].sum().item()
            n += int((chunk.numel() - 1) if m == 0 else m * ctx)
        out[g] = {"bpb": nll / math.log(2) / info["bytes"], "bytes": info["bytes"], "tokens": info["tokens"]}
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=262144)
    ap.add_argument("--micro", type=int, default=32, help="sequences per micro-batch")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = one epoch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    data_dir, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    amp = device.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
    train = load(data_dir / "train.bin", meta["dtype"])
    n_seq = (len(train) - 1) // a.ctx
    micro = min(a.micro, max(1, a.batch_tokens // a.ctx))
    accum = max(1, a.batch_tokens // (a.ctx * micro))
    steps = a.max_steps or n_seq // (micro * accum)
    model = LM(meta["vocab"], a.d, a.layers, a.heads, a.ctx).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_emb = model.emb.weight.numel()
    fwd = torch.compile(model) if a.compile else model
    decay = [p for n, p in model.named_parameters() if p.dim() == 2]
    other = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=amp)
    order = np.random.permutation(n_seq)  # seed-dependent data order, one epoch
    warm = max(1, int(a.warmup * steps))
    t0, log = time.time(), []
    for step in range(steps):
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for k in range(accum):
            idx = order[(step * accum + k) * micro:(step * accum + k + 1) * micro]
            seq = np.stack([train[i * a.ctx:(i + 1) * a.ctx + 1] for i in idx]).astype(np.int64)
            seq = torch.from_numpy(seq).to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = fwd(seq[:, :-1])
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), seq[:, 1:].reshape(-1)) / accum
            loss.backward()
            loss_acc += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == steps - 1:
            el = time.time() - t0
            log.append({"step": step, "loss": loss_acc, "lr": lr, "sec": round(el)})
            print(f"step {step}/{steps} loss {loss_acc:.4f} lr {lr:.2e} {el:.0f}s", flush=True)
    res = {"args": vars(a), "params": n_params, "emb_params": n_emb, "steps": steps,
           "train_tokens": steps * accum * micro * a.ctx, "train_bytes_per_token": meta["train"]["bytes"] / meta["train"]["tokens"],
           "seconds": round(time.time() - t0), "val": evaluate(model, data_dir, meta, a.ctx, device, amp), "log": log,
           "tokenizer_sha256": meta["tokenizer_sha256"]}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps({g: round(v["bpb"], 4) for g, v in res["val"].items()}), flush=True)


if __name__ == "__main__":
    main()
