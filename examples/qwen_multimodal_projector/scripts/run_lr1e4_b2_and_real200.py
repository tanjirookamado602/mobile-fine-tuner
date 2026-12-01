#!/usr/bin/env python3
"""
PyTorch FP32 runner for:
1) --lr1e4_b2: 100 steps on real100_b2.bin, Adam lr=1e-4, warmup(max(10, 5%))+cosine, clip_grad_norm=1.0
   + optional --perturb_seeds S1..S5 (1e-7 relative noise on initial weights)
2) --real200_3ep: 150 steps on real200_3ep_b4.bin (200 images x 3 epochs, B=4), Adam lr=1e-4, warmup+cosine, clip_grad_norm=1.0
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


def lb(name, shape, dtype=torch.float32):
    return torch.from_numpy(np.fromfile(f"{DATA_DIR}/{name}", dtype=np.float32).reshape(shape).copy()).to(dtype)


def make_params(perturb_seed=None, perturb_scale=1e-7, dtype=torch.float32):
    params = [
        nn.Parameter(lb("ln_w.bin", (768,), dtype)),
        nn.Parameter(lb("ln_b.bin", (768,), dtype)),
        nn.Parameter(lb("W1.bin", (896, 768), dtype)),
        nn.Parameter(lb("b1.bin", (896,), dtype)),
        nn.Parameter(lb("W2.bin", (896, 896), dtype)),
        nn.Parameter(lb("b2.bin", (896,), dtype)),
        nn.Parameter(torch.full((1,), 0.4633 / math.sqrt(896.0), dtype=dtype)),
        nn.Parameter(lb("pos_embed.bin", (1, 64, 896), dtype)),
    ]
    if perturb_seed is not None:
        g = torch.Generator().manual_seed(perturb_seed)
        with torch.no_grad():
            for p in params:
                nrm = float(p.norm().item())
                if nrm > 0.0:
                    noise = torch.randn(p.shape, generator=g, dtype=dtype)
                    nn_nrm = float(noise.norm().item())
                    if nn_nrm > 0.0:
                        p.add_(noise * (perturb_scale * nrm / nn_nrm))
    return params


def scheduled_lr(base_lr, update_idx, total_updates):
    warmup = max(10, int(0.05 * total_updates))
    if update_idx < warmup:
        return base_lr * (max(1, update_idx) / max(1, warmup))
    prog = (update_idx - warmup) / max(1, total_updates - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


def run_batches(model, bin_path, base_lr=1e-4, clip_norm=1.0, perturb_seed=None, perturb_scale=1e-7, dtype=torch.float32, tag="unperturbed", ckpt_dir=None):
    params = make_params(perturb_seed=perturb_seed, perturb_scale=perturb_scale, dtype=dtype)
    opt = torch.optim.Adam(params, lr=base_lr, betas=(0.9, 0.999), eps=1e-8)
    losses = []
    done_steps = 0
    prefix = "PT64" if dtype == torch.float64 else "PT32"
    ckpt_file = f"{ckpt_dir}/{prefix.lower()}_{tag}.pt" if ckpt_dir else None
    if ckpt_file and os.path.exists(ckpt_file):
        st = torch.load(ckpt_file, weights_only=False)
        done_steps = int(st["done_steps"])
        losses = list(st["losses"])
        with torch.no_grad():
            for p, saved_p in zip(params, st["params"]):
                p.copy_(saved_p.to(dtype))
        opt.load_state_dict(st["opt_state"])
        print(f"  [Resume] Loaded {ckpt_file} at step {done_steps}", flush=True)
    t0 = time.time()
    with open(bin_path, "rb") as rf:
        nsteps, bsz = struct.unpack("<ii", rf.read(8))
        for s in range(1, nsteps + 1):
            pair = []
            for _ in range(bsz):
                T = struct.unpack("<i", rf.read(4))[0]
                feat = np.frombuffer(rf.read(64 * 768 * 4), dtype=np.float32).reshape(64, 768).copy()
                ids = np.frombuffer(rf.read(T * 4), dtype=np.int32).copy()
                lbs = np.frombuffer(rf.read(T * 4), dtype=np.int32).copy()
                pair.append((feat, ids, lbs))
            if s <= done_steps:
                continue
            max_t = max(len(x[1]) for x in pair)
            vf = torch.stack([torch.from_numpy(x[0]) for x in pair]).to(dtype)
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
            ln_w, ln_b, W1, b1, W2, b2, scale, pos_embed = params
            ln_out = F.layer_norm(vf, (768,), ln_w, ln_b, eps=1e-5)
            h1 = F.linear(ln_out, W1, b1)
            act = F.gelu(h1, approximate="tanh")
            h2 = F.linear(act, W2, b2)
            ptok = h2 * scale + pos_embed
            sp = torch.cat([ptok, te], dim=1)
            logits = model(inputs_embeds=sp, attention_mask=am, position_ids=pos).logits
            loss = F.cross_entropy(logits[:, :pred_seq, :].reshape(-1, 151936), tg.reshape(-1), reduction="mean")
            loss.backward()
            if clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=clip_norm)
            cur_lr = scheduled_lr(base_lr, s, nsteps)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.step()
            losses.append(float(loss.item()))
            if ckpt_file and (s % 5 == 0 or s == nsteps):
                os.makedirs(ckpt_dir, exist_ok=True)
                tmp = f"{ckpt_file}.tmp"
                torch.save({
                    "done_steps": s,
                    "losses": losses,
                    "params": [p.detach().cpu().clone() for p in params],
                    "opt_state": opt.state_dict(),
                }, tmp)
                os.replace(tmp, ckpt_file)
            if s <= 3 or s % 10 == 0 or s == nsteps:
                print(f"  {prefix} ({tag}) Step {s:3d}/{nsteps}: {losses[-1]:.8f} (lr={cur_lr:.2e}, {time.time()-t0:.1f}s)", flush=True)
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    ap.add_argument("--lr1e4_b2", action="store_true")
    ap.add_argument("--perturb_seeds", type=int, nargs="*", default=[])
    ap.add_argument("--perturb_scale", type=float, default=1e-7)
    ap.add_argument("--out_perturb", type=str, default=None)
    ap.add_argument("--real200_3ep", action="store_true")
    ap.add_argument("--ckpt_dir", type=str, default=f"{DATA_DIR}/pt_ckpts")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dtype = torch.float64 if args.dtype == "fp64" else torch.float32
    dtag = "pt64" if args.dtype == "fp64" else "pt"

    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False

    if args.lr1e4_b2:
        l_base = run_batches(m, f"{DATA_DIR}/real100_b2.bin", base_lr=1e-4, clip_norm=1.0, perturb_seed=None, dtype=dtype, tag="lr1e4_b2", ckpt_dir=args.ckpt_dir)
        with open(f"{DATA_DIR}/{dtag}_lr1e4_b2_100.json", "w") as f:
            json.dump(l_base, f, indent=2)

    if args.perturb_seeds:
        if args.out_perturb:
            p_path = args.out_perturb
        elif abs(args.perturb_scale - 1e-7) < 1e-12:
            p_path = f"{DATA_DIR}/pt_lr1e4_b2_perturbed.json"
        else:
            p_path = f"{DATA_DIR}/pt_lr1e4_b2_perturbed_{args.perturb_scale:.0e}.json"
        res = json.load(open(p_path)) if os.path.exists(p_path) else {}
        scale_tag = "" if abs(args.perturb_scale - 1e-7) < 1e-12 else f"_s{args.perturb_scale:.0e}"
        for sd in args.perturb_seeds:
            if str(sd) in res and len(res[str(sd)]) == 100:
                print(f"  [Skip] seed={sd} already completed in {p_path}", flush=True)
                continue
            res[str(sd)] = run_batches(
                m, f"{DATA_DIR}/real100_b2.bin", base_lr=1e-4, clip_norm=1.0,
                perturb_seed=sd, perturb_scale=args.perturb_scale, dtype=dtype,
                tag=f"lr1e4{scale_tag}_seed={sd}", ckpt_dir=args.ckpt_dir,
            )
            with open(p_path, "w") as f:
                json.dump(res, f, indent=2)

    if args.real200_3ep:
        l_200 = run_batches(m, f"{DATA_DIR}/real200_3ep_b4.bin", base_lr=1e-4, clip_norm=1.0, perturb_seed=None, dtype=dtype, tag="real200_3ep_b4", ckpt_dir=args.ckpt_dir)
        with open(f"{DATA_DIR}/{dtag}_real200_3ep_150.json", "w") as f:
            json.dump(l_200, f, indent=2)


if __name__ == "__main__":
    main()
