#!/usr/bin/env python3
"""
Stage 1 parity generator & PyTorch reference:
1) Export 50 diverse batches from train.jsonl + visual_features.npy -> batches_50.bin
   and compute PyTorch FP64 vs PyTorch FP32 losses -> pt_50batches.json
2) Run 20 training steps in PyTorch FP64 (saving weights W_fp64[0..19] to pt64_weights_20.bin)
   and evaluate PyTorch FP32 with weights reset to W_fp64[t] at each step -> pt_20synced.json
3) Export 100 different B=2 batches from train.jsonl -> real100_b2.bin, and test B=2 Step 1 FP64 vs FP32.
"""

import json
import math
import os
import random
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

DATA_DIR = "data/parity_test"
MODEL_DIR = "models/Qwen2.5-0.5B"


def lb(name, shape, dtype):
    return torch.from_numpy(np.fromfile(f"{DATA_DIR}/{name}", dtype=np.float32).reshape(shape).copy()).to(dtype)


def init_projector_params(dtype):
    ln_w = nn.Parameter(lb("ln_w.bin", (768,), dtype))
    ln_b = nn.Parameter(lb("ln_b.bin", (768,), dtype))
    W1 = nn.Parameter(lb("W1.bin", (896, 768), dtype))
    b1 = nn.Parameter(lb("b1.bin", (896,), dtype))
    W2 = nn.Parameter(lb("W2.bin", (896, 896), dtype))
    b2 = nn.Parameter(lb("b2.bin", (896,), dtype))
    scale = nn.Parameter(torch.full((1,), 0.4633 / math.sqrt(896.0), dtype=dtype))
    pos_embed = nn.Parameter(lb("pos_embed.bin", (1, 64, 896), dtype))
    return [ln_w, ln_b, W1, b1, W2, b2, scale, pos_embed]


def proj_forward(v_feat, params):
    ln_w, ln_b, W1, b1, W2, b2, scale, pos_embed = params
    ln_out = F.layer_norm(v_feat, (768,), ln_w, ln_b, eps=1e-5)
    h1 = F.linear(ln_out, W1, b1)
    act = F.gelu(h1, approximate="tanh")
    h2 = F.linear(act, W2, b2)
    return h2 * scale + pos_embed


def write_weights(f, params):
    for p in params:
        p.detach().cpu().float().numpy().astype(np.float32).tofile(f)


def main():
    t_all = time.time()
    # Load dataset rows and visual features
    with open("data/multimodal_splits/train.jsonl") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    feats = np.load("data/vision_features/visual_features.npy").astype(np.float32)  # [50, 64, 768]

    # Export 50 diverse batches (rows 0..49)
    batches_50 = []
    with open(f"{DATA_DIR}/batches_50.bin", "wb") as bf:
        bf.write(struct.pack("<i", 50))
        for i in range(50):
            r = rows[i]
            in_ids = np.array(r["input_ids"], dtype=np.int32)
            lbls = np.array(r["labels"], dtype=np.int32)
            feat = feats[i % feats.shape[0]]
            bf.write(struct.pack("<i", len(in_ids)))
            feat.tofile(bf)
            in_ids.tofile(bf)
            lbls.tofile(bf)
            batches_50.append((feat, in_ids, lbls))
    print(f"Exported {DATA_DIR}/batches_50.bin (50 diverse batches)")

    # Export 100 B=2 batches (deterministic shuffled pairs across rows 0..75)
    rng = random.Random(2026)
    real_batches = []
    with open(f"{DATA_DIR}/real100_b2.bin", "wb") as rf:
        rf.write(struct.pack("<ii", 100, 2))
        for s in range(100):
            idx_a, idx_b = rng.sample(range(len(rows)), 2)
            pair = []
            for idx in (idx_a, idx_b):
                r = rows[idx]
                in_ids = np.array(r["input_ids"], dtype=np.int32)
                lbls = np.array(r["labels"], dtype=np.int32)
                feat = feats[idx % feats.shape[0]]
                rf.write(struct.pack("<i", len(in_ids)))
                feat.tofile(rf)
                in_ids.tofile(rf)
                lbls.tofile(rf)
                pair.append((feat, in_ids, lbls))
            real_batches.append(pair)
    print(f"Exported {DATA_DIR}/real100_b2.bin (100 B=2 batches)")

    # Fixed parity batch for 20-step synced test
    v_fix = lb("visual_features.bin", (1, 64, 768), torch.float64)
    ids_fix = torch.from_numpy(np.fromfile(f"{DATA_DIR}/input_ids.bin", dtype=np.int32).copy()).long().unsqueeze(0)
    lbl_fix = torch.from_numpy(np.fromfile(f"{DATA_DIR}/labels.bin", dtype=np.int32).copy()).long()
    targets_fix = torch.full((97,), -100, dtype=torch.long)
    targets_fix[63 : 63 + len(lbl_fix)] = lbl_fix

    # --- Load PyTorch FP64 ---
    print("\nLoading Qwen2.5-0.5B in FP64...", flush=True)
    m64 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float64)
    m64.eval()
    for p in m64.parameters():
        p.requires_grad = False

    params64 = init_projector_params(torch.float64)
    l64_50 = []
    with torch.no_grad():
        for i, (feat, in_ids, lbls) in enumerate(batches_50):
            vf = torch.from_numpy(feat.copy()).double().unsqueeze(0)
            idt = torch.from_numpy(in_ids.copy()).long().unsqueeze(0)
            lbt = torch.from_numpy(lbls.copy()).long()
            te = m64.model.embed_tokens(idt)
            sp = torch.cat([proj_forward(vf, params64), te], dim=1)
            logits = m64(inputs_embeds=sp).logits
            pred_seq = sp.shape[1] - 1
            tg = torch.full((pred_seq,), -100, dtype=torch.long)
            tg[63 : 63 + len(lbt)] = lbt
            loss = F.cross_entropy(logits[0, :pred_seq], tg, reduction="mean")
            l64_50.append(float(loss.item()))
    print(f"PT FP64 50-batch done in {time.time() - t_all:.1f}s (mean={np.mean(l64_50):.6f})", flush=True)

    # 20 steps in FP64 saving weights before each step t=0..19
    opt64 = torch.optim.Adam(params64, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    te_fix_64 = m64.model.embed_tokens(ids_fix).detach()
    l64_20 = []
    with open(f"{DATA_DIR}/pt64_weights_20.bin", "wb") as wf:
        for s in range(20):
            write_weights(wf, params64)
            opt64.zero_grad()
            sp = torch.cat([proj_forward(v_fix, params64), te_fix_64], dim=1)
            logits = m64(inputs_embeds=sp).logits
            loss = F.cross_entropy(logits[0, :97], targets_fix, reduction="mean")
            l64_20.append(float(loss.item()))
            loss.backward()
            opt64.step()
            print(f"  PT64 Step {s+1:2d}/20: {l64_20[-1]:.8f}", flush=True)

    # Unload FP64 model to keep RAM low
    del m64
    import gc
    gc.collect()

    # --- Load PyTorch FP32 ---
    print("\nLoading Qwen2.5-0.5B in FP32...", flush=True)
    m32 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    m32.eval()
    for p in m32.parameters():
        p.requires_grad = False

    params32 = init_projector_params(torch.float32)
    l32_50 = []
    with torch.no_grad():
        for feat, in_ids, lbls in batches_50:
            vf = torch.from_numpy(feat.copy()).float().unsqueeze(0)
            idt = torch.from_numpy(in_ids.copy()).long().unsqueeze(0)
            lbt = torch.from_numpy(lbls.copy()).long()
            te = m32.model.embed_tokens(idt)
            sp = torch.cat([proj_forward(vf, params32), te], dim=1)
            logits = m32(inputs_embeds=sp).logits
            pred_seq = sp.shape[1] - 1
            tg = torch.full((pred_seq,), -100, dtype=torch.long)
            tg[63 : 63 + len(lbt)] = lbt
            loss = F.cross_entropy(logits[0, :pred_seq], tg, reduction="mean")
            l32_50.append(float(loss.item()))
    print(f"PT FP32 50-batch done (mean={np.mean(l32_50):.6f})", flush=True)

    # Evaluate PyTorch FP32 at the exact synced W_fp64[0..19] weights
    l32_synced20 = []
    te_fix_32 = m32.model.embed_tokens(ids_fix).detach()
    v_fix_32 = v_fix.float()
    shapes = [p.shape for p in params32]
    nums = [p.numel() for p in params32]
    with open(f"{DATA_DIR}/pt64_weights_20.bin", "rb") as wf, torch.no_grad():
        for s in range(20):
            for p, sh, n in zip(params32, shapes, nums):
                arr = np.frombuffer(wf.read(n * 4), dtype=np.float32).reshape(sh)
                p.copy_(torch.from_numpy(arr.copy()))
            sp = torch.cat([proj_forward(v_fix_32, params32), te_fix_32], dim=1)
            logits = m32(inputs_embeds=sp).logits
            loss = F.cross_entropy(logits[0, :97], targets_fix, reduction="mean")
            l32_synced20.append(float(loss.item()))

    with open(f"{DATA_DIR}/pt_stage1_ref.json", "w") as f:
        json.dump({
            "pt64_50": l64_50,
            "pt32_50": l32_50,
            "pt64_20": l64_20,
            "pt32_synced20": l32_synced20,
        }, f, indent=2)
    print(f"Saved {DATA_DIR}/pt_stage1_ref.json (total {time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
