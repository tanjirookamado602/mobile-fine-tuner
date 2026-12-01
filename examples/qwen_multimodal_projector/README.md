# Qwen2.5-0.5B Multimodal Visual Projector — Parity & Reproduction Guide

**Branch:** `feature/qwen-multimodal-projector`  
**Scope:** FP32 PyTorch-vs-C++ correctness parity, Colab T4 reference validation, and reproduction commands for all figures and unit tests. *(Note: On-device system/memory/power/`Q8_0`/Android-OpenBLAS optimization work is paused until FP32 parity and correctness checks finish.)*

---

## 1. Clean Branch Stack & `operator/` Isolation

All changes are split cleanly into a three-branch stack on top of the untouched upstream PR branch `feature/core-backward-ops` (`a2c3650`):

| Branch | Base | Scope |
|:---|:---|:---|
| `feature/core-backward-ops` (`a2c3650`) | Upstream PR base | Untouched (`29/29` `ctest` passing). |
| `fix/softmax-double-accumulation` | `feature/core-backward-ops` | **4 `operator/` correctness files only:** `operator/finetune_ops/core/ops.cpp` (`double` reduction in `softmax` with direct `static_cast<double>(x) / sum` division, `log_softmax`, `cross_entropy_loss`), `operator/finetune_ops/core/lm_loss.cpp` (`double` `denom` in `LMCrossEntropyBackward` & `selected_token_lm_cross_entropy`), `operator/finetune_ops/core/test_softmax_double_accumulation.cpp` (`V=151,936` FP64 reference tests `< 2e-6`), `operator/CMakeLists.txt` (test target). |
| `feature/qwen-q8-memory` | `fix/softmax-double-accumulation` | **6 `operator/` memory/OpenMP files only (system optimization paused):** `operator/CMakeLists.txt` (`-fopenmp`), `operator/finetune_ops/core/lm_loss.cpp` (OpenMP/`w_is_f32` fast paths), `operator/finetune_ops/core/quant_ops.h` (OpenMP `Q8_0` scratch), `operator/finetune_ops/graph/auto_model.cpp`, `operator/finetune_ops/graph/qwen_model.h`, `operator/finetune_ops/graph/qwen_model.cpp` (`allocate_weights = false`, MLP `LoRALinear` wrappers, opt-in `Q8_0` loader). |
| `feature/qwen-multimodal-projector` | `feature/qwen-q8-memory` | **Zero `operator/` diffs** vs `feature/qwen-q8-memory`; contains only `examples/qwen_multimodal_projector/`, `colab/projector_reference.py`, `parity_5step_export.py`, preprocessing scripts, figures, raw logs, and `README.md`. |

### Confirming Branch Isolation

```bash
git diff --stat feature/core-backward-ops..fix/softmax-double-accumulation      # 4 files only
git diff --stat fix/softmax-double-accumulation..feature/qwen-q8-memory        # 6 operator/ files only
git diff --stat feature/qwen-q8-memory..feature/qwen-multimodal-projector -- operator/  # empty (0 files)
```

---

## 2. Verification & Summary Results

### 2.1 `ctest` Suites & `RepeatKVSoftmaxGrad` (`USE_BLAS=OFF`) Root Cause

| Branch | Build Config | Passed / Total | Wall Time | Raw Log |
|:---|:---|:---:|:---:|:---|
| `feature/core-backward-ops` (`a2c3650`) | `Release`, `BUILD_TESTS=ON`, `USE_BLAS=ON` | **29 / 29 (100%)** | `13.77 s` | [ctest_core_backward_ops.log](../../reports/raw_logs/ctest_core_backward_ops.log) |
| `fix/softmax-double-accumulation` | `Release`, `BUILD_TESTS=ON`, `USE_BLAS=OFF` | **30 / 30 (100%)** | `20.36 s` | [ctest_fix_softmax_noblas.log](../../reports/raw_logs/ctest_fix_softmax_noblas.log) |
| `fix/softmax-double-accumulation` | `Release`, `BUILD_TESTS=ON`, `USE_BLAS=ON` | **30 / 30 (100%)** | `22.98 s` | [ctest_fix_softmax_blas.log](../../reports/raw_logs/ctest_fix_softmax_blas.log) |
| `feature/qwen-q8-memory` | `Release`, `BUILD_TESTS=ON`, `USE_BLAS=OFF` | **30 / 30 (100%)** | `11.95 s` | [ctest_qwen_q8_memory_noblas.log](../../reports/raw_logs/ctest_qwen_q8_memory_noblas.log) |
| `feature/qwen-q8-memory` | `Release`, `BUILD_TESTS=ON`, `USE_BLAS=ON` | **30 / 30 (100%)** | `11.66 s` | [ctest_qwen_q8_memory_blas.log](../../reports/raw_logs/ctest_qwen_q8_memory_blas.log) |
| `feature/qwen-multimodal-projector` | `Release`, `BUILD_TESTS=ON`, `USE_BLAS=ON` | **30 / 30 (100%)** | `11.44 s` | [ctest_qwen_multimodal_projector.log](../../reports/raw_logs/ctest_qwen_multimodal_projector.log) |
| `feature/qwen-multimodal-projector` (fresh clone E2E) | `-DUSE_BLAS=OFF` (`11.30 s`), custom OpenBLAS (`11.30 s`), fallback (`13.21 s`) + `parity_5step_runner` | **30 / 30 (100%)** | — | [fresh_clone_readme_e2e.log](../../reports/raw_logs/fresh_clone_readme_e2e.log) |

**Root cause of the prior `RepeatKVSoftmaxGrad` `USE_BLAS=OFF` discrepancy** ([repeat_kv_noblas_comparison.log](../../reports/raw_logs/repeat_kv_noblas_comparison.log)):
- On `feature/core-backward-ops` (`a2c3650`), `RepeatKVSoftmaxGrad` passed both with `USE_BLAS=OFF` (`dV_in = 0.000803595 < 1e-3`) and `USE_BLAS=ON` (`0.000798727`).
- An intermediate `softmax` implementation that multiplied by `inv_sum = static_cast<float>(1.0 / sum)` introduced 1-ULP extra `float32` rounding that pushed the `eps=1e-5f` finite-difference check slightly over threshold when `USE_BLAS=OFF` (`dV_in = 0.00102756`, `[FAIL]`) while passing under OpenBLAS (`0.000585525`).
- Changing `ops.cpp` `softmax` on `fix/softmax-double-accumulation` to divide directly in `double` (`static_cast<float>(static_cast<double>(batch_result[i]) / sum)`) restored `RepeatKVSoftmaxGrad` pass under **both** `USE_BLAS=OFF` (`dV_in = 0.000686194`) and `USE_BLAS=ON` (`0.000673916`), so all **30 / 30** tests pass cleanly with or without BLAS.

### 2.2 C++ FP32 vs PyTorch (`FP64` & `FP32`) Parity Suite

All host C++ and PyTorch CPU checks use identical initial weights, batch order, right-padded `attention_mask` + `position_ids`, `GELU(approximate="tanh")`, `LayerNorm(eps=1e-5)`, `double`-accumulated softmax/CE, and Adam (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`).

| Check | Configuration | Median Rel Err | Max Rel Err | `<= 1e-5` Count | Raw Log / Summary |
|:---|:---|:---:|:---:|:---:|:---|
| **50 Diverse Batches** | Identical initial weights, `C++ FP32` vs `PyTorch FP64` | **`4.817e-07`** | **`1.724e-06`** | **50 / 50 (100%)** | [stage1_comparison_summary.log](../../reports/raw_logs/stage1_comparison_summary.log) |
| **Step-1 Gradients (`float64` eval)** | Same Step-1 weights/batch, 8 projector parameter tensors, rel L2 `C++` vs `PT FP64` (`cos >= 0.9999999994`) | `2.084e-05` (`b2`/`W1` mid; min `1.866e-05` `ln_b`) | `3.454e-05` (`pos_embed`) | `0 / 8` *(loss: `1.07e-07`)* | [step1_grad_vs_fp64_float64_eval.log](../../reports/raw_logs/step1_grad_vs_fp64_float64_eval.log) |
| **100-Step Synced (`W, m, v`)** | Reset weights + Adam `m, v` to `PT FP64` every step (`lr=1e-3`) | **`1.807e-07`** | **`6.846e-06`** (Step 20) | **100 / 100 (100%)** | [fp64_100_adam_sync_summary.log](../../reports/raw_logs/fp64_100_adam_sync_summary.log) |
| **100-Step Free vs Synced (Fixed Batch)** | `lr=1e-3` unclipped (`PT 5x 1e-7 noise`: max spread `5.641e-02`) | Free `6.834e-04`<br>Sync `1.193e-05` | Free `3.168e-01`<br>Sync `6.878e-05` | Free `1/100`<br>Sync `44/100` (vs PT32) | [perturbed_and_synced_100step_summary.log](../../reports/raw_logs/perturbed_and_synced_100step_summary.log) |
| **100-Step Free (`B=2`, Unstable)** | Real batches, `lr=1e-3`, no warmup/clip | `2.012e-02` | `4.305e-01` (Step 60) | `2 / 100` | [real100_b2_comparison.log](../../reports/raw_logs/real100_b2_comparison.log) |
| **100-Step Free (`B=2`, Stable)** | `lr=1e-4` warmup+cosine, `clip_grad_norm=1.0`, **`C++ FP32` vs `PT FP64`**<br>*(vs `PT FP32`: `med 2.732e-05`, `max 4.687e-04`, `11/100`; `PT FP32` vs `PT FP64`: `med 2.515e-05`, `max 4.442e-04`, `14/100`)* | **`1.574e-06`** | **`2.493e-05`** (Step 85) | **80 / 100** | [final_parity_suite_summary.log](../../reports/raw_logs/final_parity_suite_summary.log) |
| **200-Image × 3-Epoch (`150` `B=4` steps)** | Real COCO `val2017`, `lr=1e-4` warmup+cosine, `clip=1.0`, free-running, **`C++ FP32` vs `PT FP64`**<br>*(vs `PT FP32`: `med 1.474e-05`, `max 5.546e-05`, `47/150`; `PT FP32` vs `PT FP64`: `med 1.421e-05`, `max 5.415e-05`, `48/150`)* | **`4.140e-07`** | **`2.643e-06`** (Step 130) | **150 / 150 (100%)** | [real200_3ep_fp64_summary.log](../../reports/raw_logs/real200_3ep_fp64_summary.log) |

Key takeaways from the free-running `PyTorch FP64` reference and perturbation bands:
- **Why `FP64` is the reference (and note on `FP32`):** Because CPU `torch.nn.functional.cross_entropy` sums `float32` logits in `float32` (introducing `~1.4e-5`–`2.5e-5` noise vs `FP64` across the `151,936`-token vocabulary), while `fix/softmax-double-accumulation` accumulates softmax and cross-entropy reductions in `double`, `C++ FP32` tracks `PT FP64` within `1e-5` on **150 / 150 (100%)** steps on the 200-image × 3-epoch COCO run (`med 4.140e-07`, `max 2.643e-06`) and **80 / 100** steps on `B=2` (`med 1.574e-06`, `max 2.493e-05`). *(Note: `151,936`-vocab `double` accumulation is added precision over the vocab dimension for correctness parity now, which can be revisited later when optimizing throughput.)*
- **Perturbation bands (`5x` seeds `[201..205]` on `B=2`, `lr=1e-4`):** `PT FP32` init-noise bands give max deviation from unperturbed `PT FP32` of `6.291e-05` (`1e-7` scale), `5.342e-05` (`1e-6` scale), and `1.413e-04` (`1e-5` scale, max spread `1.834e-04`). The `C++ vs PT FP32` difference is dominated by `PT FP32`'s own single-precision softmax summation error relative to `FP64`, not by C++ implementation error.
- **200-image × 3-epoch epoch means (`PT FP64 | C++ FP32 | PT FP32`):**
  - **Epoch 1:** `4.197336 | 4.197337 (4.58e-08 vs FP64) | 4.197285 (1.24e-05 vs FP64)`
  - **Epoch 2:** `3.646367 | 3.646367 (2.05e-07 vs FP64) | 3.646305 (1.68e-05 vs FP64)`
  - **Epoch 3:** `3.555639 | 3.555641 (4.03e-07 vs FP64) | 3.555575 (1.81e-05 vs FP64)`
  - **Step 150 final:** `3.745733 | 3.745741 (2.35e-06 vs FP64) | 3.745585 (3.95e-05 vs FP64)`

### 2.3 Colab T4 Reference Summary & Generation Fixes

- **5-Epoch 5-Seed T4 Benchmark (`lr=2e-3`, `batch_size=16`, `625` updates):** `real` achieved **`2.9498 ± 0.0229`** test loss (median `2.9473`), winning `5/5` seeds over `zeroed` (`3.2563 ± 0.0037`, `+0.3065` nats), `learned_prefix` (`3.2609 ± 0.0091`, `+0.3111` nats), and `shuffled` (`3.3022 ± 0.0077`, `+0.3524` nats) ([colab_5epoch_5seed_t4_20261127.log](../../reports/raw_logs/colab_5epoch_5seed_t4_20261127.log)).
- **10-Epoch 3-Seed T4 Curve (`lr=2e-3`, `[42, 1337, 2026]`):** Validation drops from base `5.1950` `[5.1761, 5.2059]` to `2.9690` at Epoch 5 and `2.8711` at Epoch 10 (`2.8679 ± 0.0059` held-out test loss) ([colab_3seed_2e3_and_zeroed_lora_20261129.log](../../reports/raw_logs/colab_3seed_2e3_and_zeroed_lora_20261129.log)).
- **Zeroed-Image LoRA Control (`seed=42`, `r=16`, `lr=1e-5`):** At `lr=1e-5` projector-only, `real` (`3.4488` val) did not outperform `zeroed` (`3.4313` val); after adding 5 LoRA epochs (`0.746%` trainable params), `zeroed + LoRA` reached `3.1911` test loss while `real + LoRA` reached `2.9999` (`+0.1912` nats visual gain across single-seed runs; [colab_fig2_and_lora_control_summary.log](../../reports/raw_logs/colab_fig2_and_lora_control_summary.log)).
- **Colab Script Fixes (`colab/projector_reference.py`):** Default `eval_batch_size` lowered from `32` to `8` (eliminating CUDA `2.2 GB` OOM warning during evaluation), greedy decoding stops cleanly at end-of-sentence punctuation (`.`, `!`, `?` once `>= 3` tokens are emitted), and BLEU-4 uses word tokenization (`\w+`).
- **Host GPU Availability Note:** The local verification host has **no GPU** (`nvidia-smi` unavailable, `torch.cuda.is_available() == False`), so the EOS-stop and `\w+` BLEU-4 fixes were verified locally on `Qwen2.5-0.5B` CPU (`Describe the image in detail: A black dog running on green grass.`, `len_tokens: 14`; `\w+` BLEU-4 `0.8633` -> `1.0000`), while full 3-seed GPU re-runs of `real`/`zeroed` + LoRA should be launched on a Colab T4 using the commands in Section 4.

---

## 3. Build & CTest Commands

Run all commands from the repository root (`feature/qwen-multimodal-projector` checkout).

### 3.1 Build & Test Shared `operator/` (`ctest`)

```bash
# Option A: Self-contained CPU build (no external BLAS headers needed; passes 30/30)
cmake -S operator -B operator/build_tests \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=OFF -DUSE_BLAS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build operator/build_tests -j4
ctest --test-dir operator/build_tests --output-on-failure

# Option B: OpenBLAS build (passes 30/30; if cblas.h is in a custom prefix such as
# $HOME/openblas_install instead of /usr/include, pass include & library flags explicitly)
cmake -S operator -B operator/build_tests_blas \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=OFF -DUSE_BLAS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DBLAS_LIBRARIES="$HOME/openblas_install/lib/libopenblas.so" \
  -DCMAKE_CXX_FLAGS="-I$HOME/openblas_install/include"
cmake --build operator/build_tests_blas -j4
ctest --test-dir operator/build_tests_blas --output-on-failure
```

*(Note: If `find_package(BLAS)` finds no system BLAS, CMake falls back to pure C++ automatically and passes 30/30 (`13.21 s`); passing a custom `-DBLAS_LIBRARIES=...` without `-DCMAKE_CXX_FLAGS="-I<prefix>/include"` fails at `ops.cpp:27` unless `/usr/include/cblas.h` exists — use Option A or pass both flags as in Option B.)*

### 3.2 Build C++ Parity Runner

```bash
cmake -S examples/qwen_multimodal_projector -B examples/qwen_multimodal_projector/build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build examples/qwen_multimodal_projector/build --target parity_5step_runner -j4
```

*(Prerequisites in repo root: `models/Qwen2.5-0.5B` and `data/multimodal_splits/` / `data/vision_features/visual_features.npy` for initial `parity_5step_export.py` exports.)*

---

## 4. Exact Commands to Reproduce Every Figure

Python environment notes:
- Export `PY_TORCH` pointing to a Python environment with `torch`, `transformers`, `numpy`, `Pillow` (for example `export PY_TORCH=~/hf_env/bin/python`, or `export PY_TORCH=python3` if your active virtualenv already has them).
- Use `python3` with `matplotlib` + `numpy` for `plot_all_figures.py` (`--which colab` works standalone from committed raw logs; `--which parity|stable|real200|all` require generating the `data/parity_test/` JSON files first).

### Figure A: `reports/figures/parity_100step_loss_and_error.png` (+ 100-Step FP64 Adam-Synced Check)

Fixed-batch 100-step FP32 CPU trajectories (`lr=1e-3`): unperturbed PyTorch (`threads=2`, `threads=4`), 5× perturbed PyTorch (`1e-7` relative init noise), C++ free-running, and C++ weight-synced every step (plus Stage 1 50-batch & 100-step FP64 `(W, m, v)` Adam-synced checks):

```bash
# 1. Export fixed initial weights & Step 1..5 batch
$PY_TORCH parity_5step_export.py

# 2. Export 50 diverse batches + 100 B=2 batches + FP64 50-batch/20-synced references
$PY_TORCH examples/qwen_multimodal_projector/scripts/run_stage1_pt_fp64.py

# 3. PyTorch FP32 fixed-batch 100-step runs (4-thread, 2-thread w/ saved weights, 5x 1e-7 perturbed)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY_TORCH examples/qwen_multimodal_projector/scripts/run_100step_pt.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH examples/qwen_multimodal_projector/scripts/run_stage2_pt.py \
  --threads 2 --save_weights --perturb_seeds 101 102 103 104 105

# 4. C++ FP32 fixed-batch 100-step free-running and step-synced runs
OMP_NUM_THREADS=4 ./examples/qwen_multimodal_projector/build/parity_5step_runner \
  --steps 100 --out_json data/parity_test/cpp_losses.json
OMP_NUM_THREADS=2 ./examples/qwen_multimodal_projector/build/parity_5step_runner \
  --steps 100 --sync_weights data/parity_test/pt32_weights_100.bin \
  --out_json data/parity_test/cpp_synced100_pt32.json

# 5. (Companion check) 100-step PyTorch FP64 saving (W, m, v) + C++ Adam-synced parity
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH examples/qwen_multimodal_projector/scripts/run_fp64_100_sync_adam.py
OMP_NUM_THREADS=2 ./examples/qwen_multimodal_projector/build/parity_5step_runner \
  --steps 100 --sync_adam data/parity_test/pt64_adam_sync_100.bin \
  --save_post_weights data/parity_test/cpp_post_weights_100.bin \
  --out_json data/parity_test/cpp_sync_adam_100.json

# 6. Plot reports/figures/parity_100step_loss_and_error.png (and real_b2_100step_parity.png)
python3 -B examples/qwen_multimodal_projector/scripts/plot_all_figures.py --which parity
```

### Figure B: `reports/figures/real_b2_100step_parity.png`

Real multi-batch (`B=2`, `lr=1e-3`, unclipped) 100-step divergence baseline:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH examples/qwen_multimodal_projector/scripts/run_stage2_pt.py \
  --threads 2 --real100
OMP_NUM_THREADS=2 ./examples/qwen_multimodal_projector/build/parity_5step_runner \
  --steps 100 --real_batches data/parity_test/real100_b2.bin \
  --out_json data/parity_test/cpp_real100_losses.json
python3 -B examples/qwen_multimodal_projector/scripts/plot_all_figures.py --which parity
```

### Figure C: `reports/figures/cpp_vs_pt_stable_lr1e4_b2_100step.png`

Requires `ln_w.bin..pos_embed.bin`, `visual_features.bin`, `input_ids.bin`, `labels.bin`, and `real100_b2.bin` from **Figure A steps 1–2** (`parity_5step_export.py` and `run_stage1_pt_fp64.py`). Stable free-running `B=2` 100-step C++ vs PyTorch (`FP64` reference & `FP32` baseline, `lr=1e-4`, linear warmup + cosine decay, `clip_grad_norm=1.0`) overlaid with 5× `1e-7`, `1e-6`, and `1e-5` perturbed PyTorch FP32 bands:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH -u examples/qwen_multimodal_projector/scripts/run_lr1e4_b2_and_real200.py \
  --threads 2 --lr1e4_b2 --perturb_seeds 201 202 203 204 205 --perturb_scale 1e-7
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH -u examples/qwen_multimodal_projector/scripts/run_lr1e4_b2_and_real200.py \
  --threads 2 --perturb_seeds 201 202 203 204 205 --perturb_scale 1e-6 --out_perturb data/parity_test/pt_lr1e4_b2_perturbed_1e-6.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH -u examples/qwen_multimodal_projector/scripts/run_lr1e4_b2_and_real200.py \
  --threads 2 --perturb_seeds 201 202 203 204 205 --perturb_scale 1e-5 --out_perturb data/parity_test/pt_lr1e4_b2_perturbed_1e-5.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH -u examples/qwen_multimodal_projector/scripts/run_lr1e4_b2_and_real200.py \
  --threads 2 --dtype fp64 --lr1e4_b2
OMP_NUM_THREADS=2 ./examples/qwen_multimodal_projector/build/parity_5step_runner \
  --steps 100 --real_batches data/parity_test/real100_b2.bin \
  --lr 1e-4 --warmup_cosine --clip_grad_norm 1.0 \
  --out_json data/parity_test/cpp_lr1e4_b2_100.json
python3 -B examples/qwen_multimodal_projector/scripts/plot_all_figures.py --which stable
```

### Figure D: `reports/figures/real200_3ep_cpp_vs_pt.png`

Requires `ln_w.bin..pos_embed.bin` and `visual_features.bin`/`input_ids.bin`/`labels.bin` from **Figure A step 1** (`parity_5step_export.py`). Real 200-image × 3-epoch COCO `val2017` training (`150` `B=4` steps, identical initialization, batch order, and `lr=1e-4` warmup+cosine + `clip_grad_norm=1.0`, comparing `C++ FP32` and `PT FP32` against `PT FP64`):

```bash
# 1. Download 200 COCO val2017 images, extract CLIP ViT-B/16 [64, 768] features, and write data/parity_test/real200_3ep_b4.bin
$PY_TORCH examples/qwen_multimodal_projector/scripts/prepare_real200_3ep.py

# 2. Run PyTorch FP64 reference, PyTorch FP32, and C++ FP32 (supports --ckpt_dir / --ckpt atomic 5-step resume)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH -u examples/qwen_multimodal_projector/scripts/run_lr1e4_b2_and_real200.py \
  --threads 2 --dtype fp64 --real200_3ep --ckpt_dir data/parity_test/pt_ckpts
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY_TORCH -u examples/qwen_multimodal_projector/scripts/run_lr1e4_b2_and_real200.py \
  --threads 2 --real200_3ep --ckpt_dir data/parity_test/pt_ckpts
OMP_NUM_THREADS=2 ./examples/qwen_multimodal_projector/build/parity_5step_runner \
  --steps 150 --real_batches data/parity_test/real200_3ep_b4.bin \
  --lr 1e-4 --warmup_cosine --clip_grad_norm 1.0 \
  --ckpt data/parity_test/cpp_ckpts/real200_3ep.ckpt \
  --out_json data/parity_test/cpp_real200_3ep_150.json

# 3. Generate reports/figures/real200_3ep_cpp_vs_pt.png
python3 -B examples/qwen_multimodal_projector/scripts/plot_all_figures.py --which real200
```

### Figures E & F: `reports/figures/colab_epoch_val_curve.png` and `reports/figures/colab_lora_real_vs_zeroed_control.png`

Run on Google Colab Tesla T4 GPU via `colab/projector_reference.py`:

```bash
# 5-mode 5-seed T4 reference benchmark (Table in Section 2.3)
python3 colab/projector_reference.py --epochs 5 --batch_size 16 --num_seeds 5 --resume

# Figure E (Figure 2): 3-seed lr=2e-3 curve (10 epochs = 1,250 updates)
python3 colab/projector_reference.py --modes real --seeds 42 1337 2026 --lr 2e-3 --epochs 10 --print_epoch_curve --no_drive

# Figure F: Real vs Zeroed LoRA control (20-ep projector lr=1e-5 + 5-ep LoRA r=16 lr=1e-5)
python3 colab/projector_reference.py --modes real --seeds 42 --lr 1e-5 --epochs 20 --print_epoch_curve --lora_stage --lora_rank 16 --lora_lr 1e-5 --lora_epochs 5 --no_drive
python3 colab/projector_reference.py --modes zeroed --seeds 42 --lr 1e-5 --epochs 20 --lora_stage --lora_rank 16 --lora_lr 1e-5 --lora_epochs 5 --print_epoch_curve --no_drive

# Render Figure E & Figure F from saved raw logs in reports/raw_logs/
python3 -B examples/qwen_multimodal_projector/scripts/plot_all_figures.py --which colab
```

To regenerate all six figures together and write `reports/raw_logs/final_parity_suite_summary.log`:

```bash
python3 -B examples/qwen_multimodal_projector/scripts/plot_all_figures.py --which all | tee reports/raw_logs/final_parity_suite_summary.log
```
