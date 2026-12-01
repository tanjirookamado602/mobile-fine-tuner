#!/usr/bin/env python3
"""Run 100-step FP32 parity in PyTorch (tanh GELU, Adam lr=1e-3) on data/parity_test."""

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
    return torch.from_numpy(np.fromfile(f"{DATA_DIR}/{name}", dtype=np.float32).reshape(shape).copy())


def main():
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    ln_w = nn.Parameter(lb("ln_w.bin", (768,)))
    ln_b = nn.Parameter(lb("ln_b.bin", (768,)))
    W1 = nn.Parameter(lb("W1.bin", (896, 768)))
    b1 = nn.Parameter(lb("b1.bin", (896,)))
    W2 = nn.Parameter(lb("W2.bin", (896, 896)))
    b2 = nn.Parameter(lb("b2.bin", (896,)))
    scale = nn.Parameter(torch.full((1,), 0.4633 / math.sqrt(896.0), dtype=torch.float32))
    pos_embed = nn.Parameter(lb("pos_embed.bin", (1, 64, 896)))
    params = [ln_w, ln_b, W1, b1, W2, b2, scale, pos_embed]
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)

    v_feat = lb("visual_features.bin", (1, 64, 768))
    input_ids = torch.from_numpy(np.fromfile(f"{DATA_DIR}/input_ids.bin", dtype=np.int32).copy()).long().unsqueeze(0)
    labels_raw = torch.from_numpy(np.fromfile(f"{DATA_DIR}/labels.bin", dtype=np.int32).copy()).long()
    text_embeds = model.model.embed_tokens(input_ids).detach()

    targets = torch.full((97,), -100, dtype=torch.long)
    targets[63 : 63 + len(labels_raw)] = labels_raw

    losses = []
    t0 = time.time()
    for step in range(1, 101):
        opt.zero_grad()
        ln_out = F.layer_norm(v_feat, (768,), ln_w, ln_b)
        h1 = F.linear(ln_out, W1, b1)
        act = F.gelu(h1, approximate="tanh")
        h2 = F.linear(act, W2, b2)
        p_tokens = h2 * scale + pos_embed
        spliced = torch.cat([p_tokens, text_embeds], dim=1)
        logits = model(inputs_embeds=spliced).logits
        loss = F.cross_entropy(logits[0, :97], targets, reduction="mean")
        loss.backward()
        opt.step()
        val = float(loss.item())
        losses.append(val)
        if step <= 5 or step % 10 == 0:
            print(f"  PT Step {step:3d}/100: Loss = {val:.6f} ({time.time() - t0:.1f}s)", flush=True)

    with open(f"{DATA_DIR}/pt_losses_100.json", "w") as f:
        json.dump(losses, f, indent=2)
    print(f"Saved {DATA_DIR}/pt_losses_100.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
