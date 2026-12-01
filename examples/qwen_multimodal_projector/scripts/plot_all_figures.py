#!/usr/bin/env python3
"""Unified analysis and figure generator for MobileFineTuner multimodal parity and Colab benchmarks."""

import argparse
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "data/parity_test"
FIG_DIR = "reports/figures"
LOG_DIR = "reports/raw_logs"


def plot_fig1_fixed_100step():
    cpp_free = np.array(json.load(open(f"{DATA_DIR}/cpp_losses.json")), dtype=np.float64)
    cpp_sync = np.array(json.load(open(f"{DATA_DIR}/cpp_synced100_pt32.json")), dtype=np.float64)
    pt_ref = np.array(json.load(open(f"{DATA_DIR}/pt_unperturbed_100_omp2.json")), dtype=np.float64)
    pt_omp4 = np.array(json.load(open(f"{DATA_DIR}/pt_losses_100.json")), dtype=np.float64)
    pert_dict = json.load(open(f"{DATA_DIR}/pt_perturbed_100.json"))
    pert_mat = np.array([pert_dict[str(k)] for k in sorted(map(int, pert_dict.keys()))], dtype=np.float64)

    steps = np.arange(1, len(pt_ref) + 1)
    pert_min = pert_mat.min(axis=0)
    pert_max = pert_mat.max(axis=0)
    pert_max_dev = np.max(np.abs(pert_mat - pt_ref[None, :]), axis=0) / np.abs(pt_ref)
    free_rel = np.abs(cpp_free - pt_ref) / np.abs(pt_ref)
    sync_rel = np.abs(cpp_sync - pt_ref) / np.abs(pt_ref)
    omp4_rel = np.abs(pt_omp4 - pt_ref) / np.abs(pt_ref)

    print("=== Fixed-Batch 100-Step FP32 (lr=1e-3, double-CE) ===")
    print(f"  Free C++ vs PT_ref   : med_rel={np.median(free_rel):.3e}, max_rel={free_rel.max():.3e} (Step {free_rel.argmax()+1}), <=1e-5: {int(np.sum(free_rel<=1e-5))}/{len(steps)}")
    print(f"  Synced C++ vs PT_ref : med_rel={np.median(sync_rel):.3e}, max_rel={sync_rel.max():.3e} (Step {sync_rel.argmax()+1}), <=1e-5: {int(np.sum(sync_rel<=1e-5))}/{len(steps)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=150)
    ax1.fill_between(steps, pert_min, pert_max, color="#93C5FD", alpha=0.45, label="PT FP32 5x perturbed (1e-7 init noise, min-max)")
    ax1.plot(steps, pt_ref, "-", color="#1B365D", lw=2.0, label="PyTorch FP32 (unperturbed, threads=2)")
    ax1.plot(steps, pt_omp4, ":", color="#6366F1", lw=1.4, label="PyTorch FP32 (threads=4)")
    ax1.plot(steps, cpp_free, "--", color="#DC2626", lw=1.7, label="C++ FP32 (free-running)")
    ax1.plot(steps, cpp_sync, "-.", color="#15803D", lw=1.4, alpha=0.9, label="C++ FP32 (weights synced every step)")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Cross-Entropy Loss (nats)")
    ax1.set_title("100-Step Loss Trajectories (Fixed Batch, FP32 CPU)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper right")

    ax2.fill_between(steps, 1e-8, np.maximum(pert_max_dev, 1e-8), color="#93C5FD", alpha=0.35, label="PT FP32 5x perturbed max rel dev")
    ax2.semilogy(steps, np.maximum(free_rel, 1e-9), "-", color="#DC2626", lw=1.7, label="C++ free vs PT FP32 (rel err)")
    ax2.semilogy(steps, np.maximum(omp4_rel, 1e-9), ":", color="#6366F1", lw=1.4, label="PT(4-thr) vs PT(2-thr) (rel diff)")
    ax2.semilogy(steps, np.maximum(sync_rel, 1e-9), "-", color="#15803D", lw=1.6, label="C++ synced every step vs PT FP32 (rel err)")
    ax2.axhline(1e-5, color="#0F172A", ls="--", lw=1.3, label="1e-5 target tolerance")
    ax2.set_ylim(5e-7, 1.0)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Relative Loss Difference (log scale)")
    ax2.set_title("Free Trajectory Drift vs. Per-Step Weight-Synced Error")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right")

    fig.suptitle(
        "Figure 1: C++ vs. PyTorch FP32 on CPU (Fixed Batch, Same Init, Adam lr=1e-3, double-CE)\n"
        "Note: Crossing dips in free curves (Steps 56/60) are zero-crossings; synced vs FP64 (100 steps w/ Adam m,v): med 1.81e-7, 100/100 <=1e-5.",
        fontsize=9.2, y=1.01,
    )
    fig.tight_layout()
    out1 = f"{FIG_DIR}/parity_100step_loss_and_error.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out1}")


def plot_real_b2_1e3():
    cpp = np.array(json.load(open(f"{DATA_DIR}/cpp_real100_losses.json")), dtype=np.float64)
    pt = np.array(json.load(open(f"{DATA_DIR}/pt_real100_losses.json")), dtype=np.float64)
    steps = np.arange(1, len(pt) + 1)
    abs_err = np.abs(cpp - pt)
    rel_err = abs_err / np.abs(pt)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    ax1.plot(steps, pt, "-", color="#1B365D", lw=1.8, label="PyTorch FP32 (B=2 real batches)")
    ax1.plot(steps, cpp, "--", color="#DC2626", lw=1.5, label="C++ FP32 (B=2 real batches)")
    ax1.set_xlabel("Training Step (Different B=2 Batches Each Step)")
    ax1.set_ylabel("Cross-Entropy Loss (nats)")
    ax1.set_title("100-Step Real Multi-Batch Loss (B=2, Adam lr=1e-3)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.semilogy(steps, np.maximum(rel_err, 1e-9), "-", color="#1B365D", lw=1.6, label="Relative Error |L_cpp - L_pt| / |L_pt|")
    ax2.semilogy(steps, np.maximum(abs_err, 1e-9), "--", color="#D97706", lw=1.3, alpha=0.85, label="Absolute Error |L_cpp - L_pt|")
    ax2.axhline(1e-5, color="#15803D", ls=":", lw=1.4, label="1e-5 target")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Loss Difference (log scale)")
    ax2.set_title("Real B=2 Multi-Batch Divergence Over 100 Updates")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        "Real-Data Multi-Batch Parity: 100 Steps (B=2 Right-Padded, Identical Init & Batch Order, FP32 CPU)\n"
        f"Step 1 rel={rel_err[0]:.2e} | Step 100: PT={pt[-1]:.4f}, C++={cpp[-1]:.4f} (rel={rel_err[-1]:.2e})",
        fontsize=9.2, y=1.01,
    )
    fig.tight_layout()
    out = f"{FIG_DIR}/real_b2_100step_parity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _load_pert_band(path, ref):
    d = json.load(open(path))
    seeds = sorted(map(int, d.keys()))
    mat = np.array([d[str(k)] for k in seeds], dtype=np.float64)
    pmin = mat.min(axis=0)
    pmax = mat.max(axis=0)
    max_dev = np.max(np.abs(mat - ref[None, :]), axis=0) / np.abs(ref)
    spread = (pmax - pmin) / np.abs(ref)
    return seeds, pmin, pmax, max_dev, spread


def plot_stable_lr1e4_b2():
    cpp = np.array(json.load(open(f"{DATA_DIR}/cpp_lr1e4_b2_100.json")), dtype=np.float64)
    pt = np.array(json.load(open(f"{DATA_DIR}/pt_lr1e4_b2_100.json")), dtype=np.float64)
    pt64_path = f"{DATA_DIR}/pt64_lr1e4_b2_100.json"
    pt64 = np.array(json.load(open(pt64_path)), dtype=np.float64) if os.path.exists(pt64_path) else None

    n = len(pt)
    assert len(cpp) == n and (pt64 is None or len(pt64) == n), "Length mismatch in lr1e4_b2 JSONs"
    steps = np.arange(1, n + 1)

    bands = []
    for label, fn, fill_col, line_col, alpha in [
        ("1e-5", f"{DATA_DIR}/pt_lr1e4_b2_perturbed_1e-5.json", "#DBEAFE", "#60A5FA", 0.55),
        ("1e-6", f"{DATA_DIR}/pt_lr1e4_b2_perturbed_1e-6.json", "#93C5FD", "#2563EB", 0.45),
        ("1e-7", f"{DATA_DIR}/pt_lr1e4_b2_perturbed.json", "#3B82F6", "#1D4ED8", 0.35),
    ]:
        if os.path.exists(fn):
            seeds, pmin, pmax, max_dev, spread = _load_pert_band(fn, pt)
            bands.append((label, seeds, pmin, pmax, max_dev, spread, fill_col, line_col, alpha))

    rel_cpp_pt32 = np.abs(cpp - pt) / np.abs(pt)
    rel_cpp_pt64 = np.abs(cpp - pt64) / np.abs(pt64) if pt64 is not None else None
    rel_pt32_pt64 = np.abs(pt - pt64) / np.abs(pt64) if pt64 is not None else None

    print("=== Stable Free-Running B=2 100-Step (lr=1e-4 Warmup+Cosine, clip_grad_norm=1.0) ===")
    if pt64 is not None:
        print(f"  C++ FP32 vs PT FP64 : med_rel={np.median(rel_cpp_pt64):.3e}, max_rel={rel_cpp_pt64.max():.3e} (Step {rel_cpp_pt64.argmax()+1}), <=1e-5: {int(np.sum(rel_cpp_pt64 <= 1e-5))}/{n}")
        print(f"  PT  FP32 vs PT FP64 : med_rel={np.median(rel_pt32_pt64):.3e}, max_rel={rel_pt32_pt64.max():.3e} (Step {rel_pt32_pt64.argmax()+1}), <=1e-5: {int(np.sum(rel_pt32_pt64 <= 1e-5))}/{n}")
    print(f"  C++ FP32 vs PT FP32 : med_rel={np.median(rel_cpp_pt32):.3e}, max_rel={rel_cpp_pt32.max():.3e} (Step {rel_cpp_pt32.argmax()+1}), <=1e-5: {int(np.sum(rel_cpp_pt32 <= 1e-5))}/{n}")
    for label, seeds, pmin, pmax, max_dev, spread, *_ in bands:
        print(f"  PT FP32 {len(seeds)}x {label} init noise: med_max_dev={np.median(max_dev):.3e}, max_dev={max_dev.max():.3e} (Step {max_dev.argmax()+1}), max_spread={spread.max():.3e}")
    for s in [1, 10, 25, 50, 75, 100]:
        i = s - 1
        if pt64 is not None:
            print(f"    Step {s:3d}: FP64={pt64[i]:.6f} | C++={cpp[i]:.6f} (vs64={rel_cpp_pt64[i]:.2e}) | PT32={pt[i]:.6f} (vs64={rel_pt32_pt64[i]:.2e})")
        else:
            print(f"    Step {s:3d}: PT32={pt[i]:.6f} | C++={cpp[i]:.6f} (rel={rel_cpp_pt32[i]:.2e})")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=150)

    for label, seeds, pmin, pmax, _, _, fill_col, _, alpha in bands:
        ax1.fill_between(steps, pmin, pmax, color=fill_col, alpha=alpha,
                         label=f"PT FP32 {len(seeds)}x perturbed ({label} init noise)")
    if pt64 is not None:
        ax1.plot(steps, pt64, "-", color="#0F172A", lw=2.1, label="PyTorch FP64 (free-running)")
    ax1.plot(steps, pt, "-", color="#1E40AF", lw=1.6, alpha=0.9, label="PyTorch FP32 (unperturbed, threads=2)")
    ax1.plot(steps, cpp, "--", color="#DC2626", lw=1.6, label="C++ FP32 (free-running)")
    ax1.axvline(10, color="#64748B", ls=":", lw=1.1, label="Warmup end (Step 10 -> cosine)")
    ax1.set_xlabel("Training Step (Different B=2 Real Batches Each Step)")
    ax1.set_ylabel("Cross-Entropy Loss (nats)")
    ax1.set_title("100-Step Loss Trajectories (FP64 vs. PT FP32 vs. C++ FP32)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.3, loc="upper right")

    for label, seeds, _, _, max_dev, _, fill_col, line_col, alpha in bands:
        ax2.fill_between(steps, 1e-9, np.maximum(max_dev, 1e-9), color=fill_col, alpha=alpha * 0.85,
                         label=f"PT FP32 {label} noise max rel dev vs PT32")
        ax2.semilogy(steps, np.maximum(max_dev, 1e-9), "-", color=line_col, lw=1.0, alpha=0.8)
    if pt64 is not None:
        ax2.semilogy(steps, np.maximum(rel_pt32_pt64, 1e-9), "-.", color="#1E40AF", lw=1.6,
                     label=f"|PT FP32 - PT FP64| / |PT FP64| (med {np.median(rel_pt32_pt64):.2e})")
        ax2.semilogy(steps, np.maximum(rel_cpp_pt64, 1e-9), "-", color="#15803D", lw=1.8,
                     label=f"|C++ FP32 - PT FP64| / |PT FP64| (med {np.median(rel_cpp_pt64):.2e}, {int(np.sum(rel_cpp_pt64 <= 1e-5))}/100 <=1e-5)")
    ax2.semilogy(steps, np.maximum(rel_cpp_pt32, 1e-9), "--", color="#DC2626", lw=1.4,
                 label=f"|C++ FP32 - PT FP32| / |PT FP32| (med {np.median(rel_cpp_pt32):.2e})")
    ax2.axhline(1e-5, color="#0F172A", ls="--", lw=1.3, label="1e-5 target tolerance")
    ax2.set_ylim(5e-8, 4e-2)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Relative Loss Difference (log scale)")
    ax2.set_title("Per-Step Errors vs. PT FP64 and PT FP32 Perturbation Bands")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.0, loc="upper left")

    if pt64 is not None:
        sub = (
            f"C++ FP32 vs PT FP64: med={np.median(rel_cpp_pt64):.2e}, max={rel_cpp_pt64.max():.2e} ({int(np.sum(rel_cpp_pt64<=1e-5))}/{n} <=1e-5) | "
            f"PT FP32 vs PT FP64: med={np.median(rel_pt32_pt64):.2e}, max={rel_pt32_pt64.max():.2e}"
        )
    else:
        sub = f"C++ vs PT FP32: med={np.median(rel_cpp_pt32):.2e}, max={rel_cpp_pt32.max():.2e}"
    fig.suptitle(
        "Free-Running FP64 vs. PT FP32 vs. C++ FP32 (B=2 Real Data, lr=1e-4 Warmup+Cosine, Clip=1.0)\n" + sub,
        fontsize=9.3, y=1.02,
    )
    fig.tight_layout()
    out = f"{FIG_DIR}/cpp_vs_pt_stable_lr1e4_b2_100step.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_real200_3ep():
    cpp = np.array(json.load(open(f"{DATA_DIR}/cpp_real200_3ep_150.json")), dtype=np.float64)
    pt = np.array(json.load(open(f"{DATA_DIR}/pt_real200_3ep_150.json")), dtype=np.float64)
    pt64_path = f"{DATA_DIR}/pt64_real200_3ep_150.json"
    pt64 = np.array(json.load(open(pt64_path)), dtype=np.float64) if os.path.exists(pt64_path) else None
    n = len(pt)
    assert len(cpp) == n and (pt64 is None or len(pt64) == n), "Length mismatch in real200 JSONs"
    steps = np.arange(1, n + 1)

    rel_cpp_pt32 = np.abs(cpp - pt) / np.abs(pt)
    rel_cpp_pt64 = np.abs(cpp - pt64) / np.abs(pt64) if pt64 is not None else None
    rel_pt32_pt64 = np.abs(pt - pt64) / np.abs(pt64) if pt64 is not None else None

    ep_pt = [pt[i * 50 : (i + 1) * 50].mean() for i in range(3)]
    ep_cpp = [cpp[i * 50 : (i + 1) * 50].mean() for i in range(3)]
    ep_pt64 = [pt64[i * 50 : (i + 1) * 50].mean() for i in range(3)] if pt64 is not None else None

    print("=== Real 200-Image x 3-Epoch COCO Training (150 B=4 Steps, lr=1e-4 Warmup+Cosine, clip=1.0) ===")
    if pt64 is not None:
        print(f"  C++ FP32 vs PT FP64 : med_rel={np.median(rel_cpp_pt64):.3e}, max_rel={rel_cpp_pt64.max():.3e} (Step {rel_cpp_pt64.argmax()+1}), <=1e-5: {int(np.sum(rel_cpp_pt64 <= 1e-5))}/{n}")
        print(f"  PT  FP32 vs PT FP64 : med_rel={np.median(rel_pt32_pt64):.3e}, max_rel={rel_pt32_pt64.max():.3e} (Step {rel_pt32_pt64.argmax()+1}), <=1e-5: {int(np.sum(rel_pt32_pt64 <= 1e-5))}/{n}")
    print(f"  C++ FP32 vs PT FP32 : med_rel={np.median(rel_cpp_pt32):.3e}, max_rel={rel_cpp_pt32.max():.3e} (Step {rel_cpp_pt32.argmax()+1}), <=1e-5: {int(np.sum(rel_cpp_pt32 <= 1e-5))}/{n}")
    for e in range(3):
        if ep_pt64 is not None:
            print(f"  Epoch {e+1} Mean: FP64={ep_pt64[e]:.6f} | C++={ep_cpp[e]:.6f} (vs64={abs(ep_cpp[e]-ep_pt64[e])/ep_pt64[e]:.2e}) | PT32={ep_pt[e]:.6f} (vs64={abs(ep_pt[e]-ep_pt64[e])/ep_pt64[e]:.2e})")
        else:
            print(f"  Epoch {e+1} Mean Loss: PT={ep_pt[e]:.6f} | C++={ep_cpp[e]:.6f} (rel={abs(ep_cpp[e]-ep_pt[e])/ep_pt[e]:.3e})")
    for s in [1, 10, 50, 100, 150]:
        i = s - 1
        if pt64 is not None:
            print(f"    Step {s:3d}: FP64={pt64[i]:.6f} | C++={cpp[i]:.6f} (vs64={rel_cpp_pt64[i]:.2e}) | PT32={pt[i]:.6f} (vs64={rel_pt32_pt64[i]:.2e})")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 7.6), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.0]},
    )

    if pt64 is not None:
        ax1.plot(steps, pt64, "-", color="#0F172A", lw=2.2, alpha=0.95, label="PyTorch FP64 (reference, free-running)")
    ax1.plot(steps, pt, "--", color="#1E40AF", lw=1.6, alpha=0.9, label="PyTorch FP32 (free-running)")
    ax1.plot(steps, cpp, ":", color="#DC2626", lw=1.8, alpha=0.95, label="C++ FP32 (free-running, double-CE)")
    for xb, ep_lbl in [(50, "End Ep 1"), (100, "End Ep 2")]:
        ax1.axvline(xb, color="#64748B", ls=":", lw=1.2)
        ax1.text(xb + 1.5, 2.70, ep_lbl, fontsize=8.0, color="#475569")
    ax1.set_ylim(2.60, float(max(pt.max(), cpp.max())) * 1.03)
    ax1.set_ylabel("Cross-Entropy Loss (nats)")
    ax1.set_title(f"Training Loss Curves (Overlapping: Epoch 1 mean {ep_pt[0]:.2f} -> Epoch 3 mean {ep_pt[2]:.2f})")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.2, loc="upper right")

    if pt64 is not None:
        ax2.semilogy(steps, np.maximum(rel_cpp_pt64, 1e-9), "-", color="#15803D", lw=1.9,
                     label=f"|C++ FP32 - PT FP64| / |PT FP64| (med {np.median(rel_cpp_pt64):.2e}, {int(np.sum(rel_cpp_pt64<=1e-5))}/{n} <=1e-5)")
        ax2.semilogy(steps, np.maximum(rel_pt32_pt64, 1e-9), "-.", color="#1E40AF", lw=1.6, alpha=0.9,
                     label=f"|PT FP32 - PT FP64| / |PT FP64| (med {np.median(rel_pt32_pt64):.2e}, {int(np.sum(rel_pt32_pt64<=1e-5))}/{n} <=1e-5)")
    else:
        ax2.semilogy(steps, np.maximum(rel_cpp_pt32, 1e-9), "--", color="#DC2626", lw=1.5,
                     label=f"|C++ FP32 - PT FP32| / |PT FP32| (med {np.median(rel_cpp_pt32):.2e})")
    ax2.axhline(1e-5, color="#0F172A", ls="--", lw=1.4, label="1e-5 tolerance")
    for xb in [50, 100]:
        ax2.axvline(xb, color="#64748B", ls=":", lw=1.1)
    ax2.set_ylim(1e-8, 6e-4)
    ax2.set_xlabel("Training Step (50 B=4 steps/epoch, 200 COCO val2017 images x 3 epochs)")
    ax2.set_ylabel("Relative Error vs. PT FP64 (log scale)")
    ax2.set_title("Relative Loss Error vs. PyTorch FP64 Reference")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")

    if pt64 is not None:
        sub = (
            f"C++ FP32 vs PT FP64: med={np.median(rel_cpp_pt64):.2e}, max={rel_cpp_pt64.max():.2e} ({int(np.sum(rel_cpp_pt64<=1e-5))}/{n} <=1e-5) | "
            f"PT FP32 vs PT FP64: med={np.median(rel_pt32_pt64):.2e}, max={rel_pt32_pt64.max():.2e} ({int(np.sum(rel_pt32_pt64<=1e-5))}/{n} <=1e-5)"
        )
    else:
        sub = f"C++ vs PT FP32: med={np.median(rel_cpp_pt32):.2e}, max={rel_cpp_pt32.max():.2e}"
    fig.suptitle(
        "200 COCO Images x 3 Epochs (150 Steps, B=4, lr=1e-4 Warmup+Cosine, Clip=1.0, Threads: C++=2 / PT32=2 / PT64=4)\n" + sub,
        fontsize=9.4, y=0.99,
    )
    fig.tight_layout()
    out = f"{FIG_DIR}/real200_3ep_cpp_vs_pt.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _parse_colab_runs(txt):
    blocks = txt.split("Running Mode: ")
    out = []
    for blk in blocks[1:]:
        hdr = blk.splitlines()[0]
        m_seed = re.search(r"Seed:\s*(\d+)", hdr)
        seed = int(m_seed.group(1)) if m_seed else None
        ep0 = re.search(r"\[Epoch 0/\d+\]\s+Val Loss:\s+([0-9.]+)", blk)
        val0 = float(ep0.group(1)) if ep0 else None
        epochs, tr, va = [], [], []
        for m in re.finditer(
            r"\[Epoch\s+(\d+)/\d+\]\s+Time:\s+[0-9.]+\s+s\s+\|\s+Train Loss:\s+([0-9.]+)\s+\|\s+Val Loss:\s+([0-9.]+)",
            blk,
        ):
            epochs.append(int(m.group(1)))
            tr.append(float(m.group(2)))
            va.append(float(m.group(3)))
        lora = [float(m.group(2)) for m in re.finditer(r"\[LoRA Epoch\s+(\d+)/\d+\]\s+Time:\s+[0-9.]+\s+s\s+\|\s+Val Loss:\s+([0-9.]+)", blk)]
        m_test = re.search(r"Test Loss:\s+([0-9.]+)", blk)
        test_l = float(m_test.group(1)) if m_test else None
        out.append({"seed": seed, "val0": val0, "epochs": epochs, "train": tr, "val": va, "lora": lora, "test": test_l})
    return out


def plot_colab_figures():
    log_path = f"{LOG_DIR}/colab_3seed_2e3_and_zeroed_lora_20261129.log"
    sec1 = open(log_path).read().split("=== 2. Zeroed-Image LoRA")[0]
    runs = _parse_colab_runs(sec1)
    assert len(runs) == 3

    ep_val = np.arange(0, 11)
    ep_tr = np.arange(1, 11)
    val_mat = np.array([[r["val0"]] + r["val"] for r in runs], dtype=np.float64)
    tr_mat = np.array([r["train"] for r in runs], dtype=np.float64)
    val_mean, val_min, val_max = val_mat.mean(0), val_mat.min(0), val_mat.max(0)
    tr_mean, tr_min, tr_max = tr_mat.mean(0), tr_mat.min(0), tr_mat.max(0)
    test_vals = [r["test"] for r in runs]

    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=150)
    ax.fill_between(ep_val, val_min, val_max, color="#93C5FD", alpha=0.45, label="Val Loss min-max spread (3 seeds)")
    ax.plot(ep_val, val_mean, "o-", color="#1B365D", lw=2.2, ms=5, label="Val Loss mean (lr=2e-3, 3 seeds)")
    ax.fill_between(ep_tr, tr_min, tr_max, color="#FCA5A5", alpha=0.35, label="Train Loss min-max spread (3 seeds)")
    ax.plot(ep_tr, tr_mean, "s--", color="#DC2626", lw=1.9, ms=4, label="Train Loss mean (lr=2e-3, 3 seeds)")
    ax.annotate(
        f"Base model / random projector\n(Epoch 0: {val_mean[0]:.2f}, spread [{val_min[0]:.2f}, {val_max[0]:.2f}])",
        xy=(0, val_mean[0]), xytext=(1.3, 4.85),
        arrowprops=dict(arrowstyle="->", color="#334155"),
        fontsize=8.5, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax.axvline(5, color="#64748B", ls=":", lw=1.2, label="5-Epoch mark (625 updates)")
    ax.set_xticks(ep_val)
    ax.set_xlabel("Epoch (125 optimizer updates/epoch, batch_size=16)")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_title(
        "Figure 2: COCO Image-Captioning Projector Curves (lr=2e-3, Epochs=10, Seeds=[42, 1337, 2026])\n"
        f"Tesla T4 FP16 Autocast | Held-out Test (Epoch 10): {np.mean(test_vals):.4f} +/- {np.std(test_vals):.4f}",
        fontsize=10.2,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3, loc="upper right")
    fig.tight_layout()
    out2 = f"{FIG_DIR}/colab_epoch_val_curve.png"
    fig.savefig(out2)
    plt.close(fig)
    print(f"Saved {out2}")

    real_txt = open(f"{LOG_DIR}/colab_pilot_1e5_vs_2e3_fp16_lora_20261128.log").read().split("=== 2. Pilot:")[1].split("=== 3. Pilot:")[0]
    zero_txt = open(log_path).read().split("=== 2. Zeroed-Image LoRA")[1]
    r_real = _parse_colab_runs("Running Mode: " + real_txt.split("Running Mode: ")[1])[0]
    r_zero = _parse_colab_runs("Running Mode: " + zero_txt.split("Running Mode: ")[1])[0]

    ep_proj = np.arange(0, 21)
    ep_lora = np.arange(20, 26)
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=150)
    ax.plot(ep_proj, [r_real["val0"]] + r_real["val"], "o-", color="#1B365D", lw=1.8, ms=3.5, label="Projector Stage (real, lr=1e-5)")
    ax.plot(ep_proj, [r_zero["val0"]] + r_zero["val"], "s--", color="#64748B", lw=1.8, ms=3.5, label="Projector Stage (zeroed control, lr=1e-5)")
    ax.plot(ep_lora, [r_real["val"][-1]] + r_real["lora"], "^-", color="#15803D", lw=2.3, ms=5.5,
            label=f"+LoRA r=16 (real, lr=1e-5) -> Test {r_real['test']:.4f}")
    ax.plot(ep_lora, [r_zero["val"][-1]] + r_zero["lora"], "v--", color="#DC2626", lw=2.1, ms=5.5,
            label=f"+LoRA r=16 (zeroed control, lr=1e-5) -> Test {r_zero['test']:.4f}")
    ax.axvline(20, color="#0F172A", ls=":", lw=1.1, label="LoRA stage start (r=16, 0.746% params trainable)")
    ax.set_xlabel("Epoch (Epochs 1-20: Projector only; Epochs 21-25: Projector + Attention LoRA r=16)")
    ax.set_ylabel("Validation Cross-Entropy Loss (nats)")
    ax.set_title(
        "LoRA Conditioning Control: Real Images vs. Zeroed Images (Seed=42, lr=1e-5)\n"
        f"Zeroed+LoRA drops to Test {r_zero['test']:.4f}, while Real+LoRA reaches Test {r_real['test']:.4f} (+{r_zero['test']-r_real['test']:.4f} nats visual gain)",
        fontsize=10.0,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper right")
    fig.tight_layout()
    out3 = f"{FIG_DIR}/colab_lora_real_vs_zeroed_control.png"
    fig.savefig(out3)
    plt.close(fig)
    print(f"Saved {out3}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["new", "stable", "real200", "parity", "colab", "all"], default="new")
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    if args.which in ("parity", "all"):
        plot_fig1_fixed_100step()
        plot_real_b2_1e3()
    if args.which in ("stable", "new", "all"):
        plot_stable_lr1e4_b2()
    if args.which in ("real200", "new", "all"):
        plot_real200_3ep()
    if args.which in ("colab", "all"):
        plot_colab_figures()


if __name__ == "__main__":
    main()
