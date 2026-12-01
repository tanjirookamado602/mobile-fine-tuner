#!/usr/bin/env python3
"""
Acquire 200 real COCO val2017 images + captions locally, extract cached CLIP ViT-B/16 [64, 768] features,
and export deterministic 3-epoch B=4 training binary: data/parity_test/real200_3ep_b4.bin (150 steps = 50*3).
"""

import json
import os
import random
import struct
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel

COCO_DIR = "data/coco_data_local"
OUT_BIN = "data/parity_test/real200_3ep_b4.bin"
PROMPT_TEXT = "<|im_start|>user\nDescribe the image in detail.<|im_end|>\n<|im_start|>assistant\n"


def download_file(url, dest_path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as resp, open(dest_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def main():
    os.makedirs(COCO_DIR, exist_ok=True)
    ann_zip = f"{COCO_DIR}/annotations_trainval2017.zip"
    val_json = f"{COCO_DIR}/annotations/captions_val2017.json"
    if not os.path.exists(val_json):
        if not os.path.exists(ann_zip):
            print("Downloading annotations_trainval2017.zip (241 MB)...", flush=True)
            download_file("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_zip)
        print("Extracting captions_val2017.json...", flush=True)
        with zipfile.ZipFile(ann_zip, "r") as zf:
            for m in zf.namelist():
                if "captions_val2017" in m:
                    zf.extract(m, COCO_DIR)

    data = json.load(open(val_json))
    img_map = {img["id"]: img for img in data["images"]}
    caps_by_img = {}
    for ann in data["annotations"]:
        iid = ann["image_id"]
        if iid in img_map and len(ann["caption"].strip()) > 0:
            caps_by_img.setdefault(iid, []).append(ann["caption"].strip())

    eligible = sorted([iid for iid, cs in caps_by_img.items() if len(cs) >= 1])
    selected = eligible[:200]
    img_dir = f"{COCO_DIR}/val2017"
    os.makedirs(img_dir, exist_ok=True)

    missing = [img_map[iid] for iid in selected if not os.path.exists(f"{img_dir}/{img_map[iid]['file_name']}")]
    if missing:
        print(f"Downloading {len(missing)} COCO val2017 images...", flush=True)
        def fetch(info):
            fn = info["file_name"]
            url = info.get("coco_url") or f"http://images.cocodataset.org/val2017/{fn}"
            dst = f"{img_dir}/{fn}"
            for _ in range(3):
                try:
                    download_file(url, dst)
                    with Image.open(dst) as im:
                        im.verify()
                    return True
                except Exception:
                    if os.path.exists(dst):
                        os.remove(dst)
            return False
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(fetch, info) for info in missing]
            ok = sum(f.result() for f in as_completed(futs))
        print(f"Downloaded/verified {ok}/{len(missing)} images", flush=True)

    feat_cache = f"{COCO_DIR}/clip_200_64tok.pt"
    if os.path.exists(feat_cache):
        feats_dict = torch.load(feat_cache, weights_only=True)
    else:
        print("Extracting CLIP ViT-B/16 penultimate pooled [64, 768] features on CPU...", flush=True)
        clip_name = "openai/clip-vit-base-patch16"
        proc = CLIPImageProcessor.from_pretrained(clip_name)
        clip = CLIPVisionModel.from_pretrained(clip_name).eval()
        feats_dict = {}
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(selected), 16):
                chunk = selected[i : i + 16]
                imgs = [Image.open(f"{img_dir}/{img_map[iid]['file_name']}").convert("RGB") for iid in chunk]
                px = proc(images=imgs, return_tensors="pt")["pixel_values"]
                out = clip(pixel_values=px, output_hidden_states=True)
                patches = out.hidden_states[-2][:, 1:, :]  # [b, 196, 768]
                grid = patches.transpose(1, 2).reshape(-1, 768, 14, 14)
                pooled = F.adaptive_avg_pool2d(grid, (8, 8)).reshape(-1, 768, 64).transpose(1, 2).cpu()
                for iid, ft in zip(chunk, pooled):
                    feats_dict[iid] = ft.clone()
                if (i + len(chunk)) % 64 == 0 or i + len(chunk) == len(selected):
                    print(f"  CLIP extracted {i + len(chunk)}/{len(selected)} ({time.time()-t0:.1f}s)", flush=True)
        torch.save(feats_dict, feat_cache)

    tok = AutoTokenizer.from_pretrained("models/Qwen2.5-0.5B")
    p_ids = tok.encode(PROMPT_TEXT, add_special_tokens=False)
    rng = random.Random(42)
    bsz = 4
    epochs = 3
    steps_per_epoch = len(selected) // bsz
    total_steps = steps_per_epoch * epochs

    with open(OUT_BIN, "wb") as rf:
        rf.write(struct.pack("<ii", total_steps, bsz))
        for ep in range(epochs):
            order = selected.copy()
            rng.shuffle(order)
            for s in range(0, len(order), bsz):
                batch = order[s : s + bsz]
                for b_idx, iid in enumerate(batch):
                    cap = caps_by_img[iid][(ep + b_idx) % len(caps_by_img[iid])]
                    r_ids = tok.encode(f"{cap}<|im_end|>\n", add_special_tokens=False)
                    in_ids = np.array(p_ids + r_ids, dtype=np.int32)
                    lbls = np.array([-100] * len(p_ids) + r_ids, dtype=np.int32)
                    feat = feats_dict[iid].float().numpy().astype(np.float32)
                    rf.write(struct.pack("<i", len(in_ids)))
                    feat.tofile(rf)
                    in_ids.tofile(rf)
                    lbls.tofile(rf)
    print(f"Exported {OUT_BIN}: {total_steps} steps (3 epochs x 200 images, B={bsz})", flush=True)


if __name__ == "__main__":
    main()
