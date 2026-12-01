#!/usr/bin/env python3
"""
100-step PyTorch FP64 run on data/parity_test (Adam lr=1e-3), saving:
- pt64_adam_sync_100.bin: for each step t=1..100, (W, exp_avg m, exp_avg_sq v) BEFORE step t
- pt64_post_weights_100.bin: W AFTER step t (for verifying post-Adam update parity!)
- pt64_100_losses.json: exact FP64 loss L_pt64[0..99]
"""

import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

DATA_DIR = "data/parity_test"
MODEL_DIR = "models/Qwen2.5-0.5B"


def lb(name, shape):
    return torch.from_numpy(np.fromfile(f"{DATA_DIR}/{name}", dtype=np.float32).reshape(shape).copy()).double()


def main():
    t0 = time.time()
    m64 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float64)
    m64.eval()
    for p in m64.parameters():
        p.requires_grad = False

    params = [
        nn.Parameter(lb("ln_w.bin", (768,))),
        nn.Parameter(lb("ln_b.bin", (768,))),
        nn.Parameter(lb("W1.bin", (896, 768))),
        nn.Parameter(lb("b1.bin", (896,))),
        nn.Parameter(lb("W2.bin", (896, 896))),
        nn.Parameter(lb("b2.bin", (896,))),
        nn.Parameter(torch.full((1,), 0.4633 / math.sqrt(896.0), dtype=torch.float64)),
        nn.Parameter(lb("pos_embed.bin", (1, 64, 896))),
    ]
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)

    v_fix = lb("visual_features.bin", (1, 64, 768))
    ids_fix = torch.from_numpy(np.fromfile(f"{DATA_DIR}/input_ids.bin", dtype=np.int32).copy()).long().unsqueeze(0)
    lbl_fix = torch.from_numpy(np.fromfile(f"{DATA_DIR}/labels.bin", dtype=np.int32).copy()).long()
    te_fix = m64.model.embed_tokens(ids_fix).detach()
    tg = torch.full((97,), -100, dtype=torch.long)
    tg[63 : 63 + len(lbl_fix)] = lbl_fix

    losses = []
    with open(f"{DATA_DIR}/pt64_adam_sync_100.bin", "wb") as af, open(f"{DATA_DIR}/pt64_post_weights_100.bin", "wb") as pf:
        for step in range(1, 101):
            for p in params:
                st = opt.state.get(p, None)
                w_arr = p.detach().cpu().numpy().astype(np.float32)
                if st is None:
                    m_arr = np.zeros_like(w_arr)
                    v_arr = np.zeros_like(w_arr)
                else:
                    m_arr = st["exp_avg"].detach().cpu().numpy().astype(np.float32)
                    v_arr = st["exp_avg_sq"].detach().cpu().numpy().astype(np.float32)
                w_arr.tofile(af)
                m_arr.tofile(af)
                v_arr.tofile(af)

            opt.zero_grad()
            ln_w, ln_b, W1, b1, W2, b2, scale, pos_embed = params
            ln_out = F.layer_norm(v_fix, (768,), ln_w, ln_b, eps=1e-5)
            h1 = F.linear(ln_out, W1, b1)
            act = F.gelu(h1, approximate="tanh")
            h2 = F.linear(act, W2, b2)
            ptok = h2 * scale + pos_embed
            sp = torch.cat([ptok, te_fix], dim=1)
            logits = m64(inputs_embeds=sp).logits
            loss = F.cross_entropy(logits[0, :97], tg, reduction="mean")
            losses.append(float(loss.item()))
            loss.backward()
            opt.step()

            for p in params:
                p.detach().cpu().numpy().astype(np.float32).tofile(pf)

            if step <= 5 or step % 10 == 0 or step in (18, 19, 20, 21):
                print(f"  PT64 Step {step:3d}/100: {losses[-1]:.8f} ({time.time()-t0:.1f}s)", flush=True)

    with open(f"{DATA_DIR}/pt64_100_losses.json", "w") as f:
        json.dump(losses, f, indent=2)
    print(f"Saved pt64_100_losses.json and pt64_adam_sync_100.bin in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
