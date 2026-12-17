"""Ewaluacja BPB na odlozonym tekscie per domena (okna przesuwne, wynik per dokument).

Wymaga torcha. Konwencja: kazdy dokument to [BOS] + tokeny, oceniamy KAZDY token dokumentu dokladnie raz
(BOS nie jest oceniany; pierwszy prawdziwy token jest przewidywany z samego BOS). Mianownik BPB to bajty
tekstu dokumentu (z `*.docs.json`), taki sam dla wszystkich tokenizerow.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .bpb import bpb, nats_to_bits, weighted_bpb, window_plan, PROFIL_PUBLICZNE_ROWNE

DOMAIN_GROUP = {"pl": "pl", "en": "en", "code": "code", "math": "math"}  # agent poza srednia wazona


@torch.no_grad()
def evaluate(model, prepared: Path, ctx: int, device: str, autocast_dtype=None, stride: int | None = None,
             max_bytes_per_domain: int | None = None, batch_windows: int = 16, domains: list[str] | None = None):
    """Zwraca (per_domain, per_doc). `max_bytes_per_domain` obcina do pierwszych dokumentow (krzywa w trakcie treningu)."""
    model.eval()
    per_domain: dict[str, dict] = {}
    per_doc: list[dict] = []
    for dbin in sorted((prepared / "eval").glob("*.bin")):
        dom = dbin.stem
        if domains and dom not in domains:
            continue
        ids_all = np.fromfile(dbin, dtype=np.uint32)
        docs = json.loads((prepared / "eval" / f"{dom}.docs.json").read_text())
        offs = np.concatenate(([0], np.cumsum([d["n_ids"] for d in docs])))
        windows: list[tuple[int, np.ndarray, int, int]] = []  # (doc_idx, ids, offset_first_scored_in_targets)
        used_docs = []
        total_bytes = 0
        for di, d in enumerate(docs):
            if max_bytes_per_domain and total_bytes >= max_bytes_per_domain:
                break
            total_bytes += d["bytes"]
            used_docs.append(di)
            seq = ids_all[offs[di]:offs[di + 1]].astype(np.int64)
            for start, end, first in window_plan(len(seq), ctx, stride):
                windows.append((di, seq[start:end], first - (start + 1), 0))
        nats = np.zeros(len(docs))
        toks = np.zeros(len(docs), dtype=np.int64)
        windows.sort(key=lambda w: len(w[1]))
        for i in range(0, len(windows), batch_windows):
            part = windows[i:i + batch_windows]
            L = max(len(w[1]) for w in part)
            x = torch.zeros(len(part), L - 1, dtype=torch.long)
            y = torch.zeros(len(part), L - 1, dtype=torch.long)
            for j, (_, s, _, _) in enumerate(part):
                x[j, :len(s) - 1] = torch.from_numpy(s[:-1])
                y[j, :len(s) - 1] = torch.from_numpy(s[1:])
            x, y = x.to(device), y.to(device)
            if autocast_dtype is not None:
                with torch.autocast(device_type=device.split(":")[0], dtype=autocast_dtype):
                    nll = model.per_token_nll(x, y)
            else:
                nll = model.per_token_nll(x, y)
            nll = nll.float().cpu().numpy()
            for j, (di, s, skip, _) in enumerate(part):
                valid = nll[j, skip:len(s) - 1]
                nats[di] += float(valid.sum())
                toks[di] += valid.size
        dom_nats = dom_bytes = dom_toks = 0
        for di in used_docs:
            b = docs[di]["bytes"]
            per_doc.append({"domain": dom, "id": docs[di]["id"], "bytes": b, "tokens": int(toks[di]),
                            "bits": nats_to_bits(float(nats[di]))})
            dom_nats += float(nats[di]); dom_bytes += b; dom_toks += int(toks[di])
        per_domain[dom] = {"docs": len(used_docs), "bytes": dom_bytes, "tokens": dom_toks,
                           "bits": nats_to_bits(dom_nats), "bpb": bpb(dom_nats, dom_bytes)}
    model.train()
    return per_domain, per_doc


def summarize(per_domain: dict[str, dict]) -> dict:
    out = {"per_domain_bpb": {d: v["bpb"] for d, v in per_domain.items()}}
    g = {d: v["bpb"] for d, v in per_domain.items() if d in DOMAIN_GROUP}
    if set(PROFIL_PUBLICZNE_ROWNE) <= set(g):
        out["weighted_bpb_publiczne_rowne"] = weighted_bpb(g, PROFIL_PUBLICZNE_ROWNE)
    return out
