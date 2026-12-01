#!/usr/bin/env python3
"""
Stage 2 PyTorch FP32 parity runner:
- --save_weights: run 100 steps on data/parity_test saving W_pt32[0..99] -> pt32_weights_100.bin
- --real100: run 100 steps on B=2 different batches (real100_b2.bin) -> pt_real100_losses.json
- --perturb_seeds S1 S2 ...: run 100 steps for each seed with 1e-7 relative Gaussian noise on init weights -> pt_perturbed_100.json
"""

import argparse
import json
import math
import os
import struct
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


def make_params(perturb_seed=None):
    params = [
        nn.Parameter(lb("ln_w.bin", (768,))),
        nn.Parameter(lb("ln_b.bin", (768,))),
        nn.Parameter(lb("W1.bin", (896, 768))),
        nn.Parameter(lb("b1.bin", (896,))),
        nn.Parameter(lb("W2.bin", (896, 896))),
        nn.Parameter(lb("b2.bin", (896,))),
        nn.Parameter(torch.full((1,), 0.4633 / math.sqrt(896.0), dtype=torch.float32)),
        nn.Parameter(lb("pos_embed.bin", (1, 64, 896))),
    ]
    if perturb_seed is not None:
        g = torch.Generator().manual_seed(perturb_seed)
        with torch.no_grad():
            for p in params:
                nrm = float(p.norm().item())
                if nrm > 0.0:
                    noise = torch.randn(p.shape, generator=g, dtype=torch.float32)
                    nn_nrm = float(noise.norm().item())
                    if nn_nrm > 0.0:
                        p.add_(noise * (1e-7 * nrm / nn_nrm))
    return params


def proj_forward(v_feat, params):
    ln_w, ln_b, W1, b1, W2, b2, scale, pos_embed = params
    ln_out = F.layer_norm(v_feat, (768,), ln_w, ln_b, eps=1e-5)
    h1 = F.linear(ln_out, W1, b1)
    act = F.gelu(h1, approximate="tanh")
    h2 = F.linear(act, W2, b2)
    return h2 * scale + pos_embed


def run_fixed_100(model, te_fix, v_fix, targets_fix, save_weights_path=None, perturb_seed=None):
    params = make_params(perturb_seed=perturb_seed)
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    wf = open(save_weights_path, "wb") if save_weights_path else None
    losses = []
    t0 = time.time()
    for s in range(1, 101):
        if wf is not None:
            for p in params:
                p.detach().cpu().numpy().astype(np.float32).tofile(wf)
        opt.zero_grad()
        sp = torch.cat([proj_forward(v_fix, params), te_fix], dim=1)
        logits = model(inputs_embeds=sp).logits
        loss = F.cross_entropy(logits[0, :97], targets_fix, reduction="mean")
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if s in (1, 10, 20, 21, 50, 100):
            tag = f"seed={perturb_seed}" if perturb_seed is not None else "unperturbed"
            print(f"  PT32 ({tag}) Step {s:3d}/100: {losses[-1]:.6f} ({time.time()-t0:.1f}s)", flush=True)
    if wf is not None:
        wf.close()
    return losses


def run_real100_b2(model):
    params = make_params()
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    losses = []
    t0 = time.time()
    with open(f"{DATA_DIR}/real100_b2.bin", "rb") as rf:
        nsteps, bsz = struct.unpack("<ii", rf.read(8))
        for s in range(1, nsteps + 1):
            pair = []
            for _ in range(bsz):
                T = struct.unpack("<i", rf.read(4))[0]
                feat = np.frombuffer(rf.read(64 * 768 * 4), dtype=np.float32).reshape(64, 768).copy()
                ids = np.frombuffer(rf.read(T * 4), dtype=np.int32).copy()
                lbs = np.frombuffer(rf.read(T * 4), dtype=np.int32).copy()
                pair.append((feat, ids, lbs))
            max_t = max(len(x[1]) for x in pair)
            vf = torch.stack([torch.from_numpy(x[0]) for x in pair])
            idt = torch.full((bsz, max_t), 151643, dtype=torch.long)
            am_txt = torch.zeros((bsz, max_t), dtype=torch.long)
            for b, (_, ids, _) in enumerate(pair):
                idt[b, :len(ids)] = torch.from_numpy(ids).long()
                am_txt[b, :len(ids)] = 1
            te = model.model.embed_tokens(idt).detach()
            am = torch.cat([torch.ones((bsz, 64), dtype=torch.long), am_txt], dim=1)
            pos = am.long().cumsum(-1) - 1
            pos.masked_fill_(am == 0, 0)
            pred_seq = 64 + max_t - 1
            tg = torch.full((bsz, pred_seq), -100, dtype=torch.long)
            for b, (_, _, lbs) in enumerate(pair):
                tg[b, 63 : 63 + len(lbs)] = torch.from_numpy(lbs).long()

            opt.zero_grad()
            sp = torch.cat([proj_forward(vf, params), te], dim=1)
            logits = model(inputs_embeds=sp, attention_mask=am, position_ids=pos).logits
            loss = F.cross_entropy(logits[:, :pred_seq, :].reshape(-1, 151936), tg.reshape(-1), reduction="mean")
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            if s in (1, 10, 25, 50, 75, 100):
                print(f"  PT32 Real B=2 Step {s:3d}/100: {losses[-1]:.6f} ({time.time()-t0:.1f}s)", flush=True)
    with open(f"{DATA_DIR}/pt_real100_losses.json", "w") as f:
        json.dump(losses, f, indent=2)
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_weights", action="store_true")
    ap.add_argument("--real100", action="store_true")
    ap.add_argument("--perturb_seeds", type=int, nargs="*", default=[])
    ap.add_argument("--out_perturb", type=str, default=f"{DATA_DIR}/pt_perturbed_100.json")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    v_fix = lb("visual_features.bin", (1, 64, 768))
    ids_fix = torch.from_numpy(np.fromfile(f"{DATA_DIR}/input_ids.bin", dtype=np.int32).copy()).long().unsqueeze(0)
    lbl_fix = torch.from_numpy(np.fromfile(f"{DATA_DIR}/labels.bin", dtype=np.int32).copy()).long()
    te_fix = model.model.embed_tokens(ids_fix).detach()
    targets_fix = torch.full((97,), -100, dtype=torch.long)
    targets_fix[63 : 63 + len(lbl_fix)] = lbl_fix

    if args.save_weights:
        l_unpert = run_fixed_100(model, te_fix, v_fix, targets_fix, save_weights_path=f"{DATA_DIR}/pt32_weights_100.bin")
        with open(f"{DATA_DIR}/pt_unperturbed_100_omp2.json", "w") as f:
            json.dump(l_unpert, f, indent=2)

    if args.real100:
        run_real100_b2(model)

    if args.perturb_seeds:
        res = {}
        if os.path.exists(args.out_perturb):
            with open(args.out_perturb) as f:
                res = json.load(f)
        for seed in args.perturb_seeds:
            res[str(seed)] = run_fixed_100(model, te_fix, v_fix, targets_fix, perturb_seed=seed)
            with open(args.out_perturb, "w") as f:
                json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
