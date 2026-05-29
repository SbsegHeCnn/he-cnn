# Encrypted CNN inference for PneumoniaMNIST

End-to-end pipeline that turns a small PyTorch CNN for pneumonia X-ray
classification into a polynomial-activation variant suitable for
fully-homomorphic encryption, then runs single-image inference under
CKKS / OpenFHE 1.5.1 at HEStd_128_classic security.

The repository ships the trained baseline + polynomial-CNN checkpoints
and the OpenFHE C++ implementation needed to reproduce the headline
encrypted-inference result on PneumoniaMNIST (5 856 chest X-rays, binary
classification).

## Setup

### Python side

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

All Python scripts are run **from the project root** so `he_cnn`
resolves as an importable package.

### C++ side

OpenFHE 1.5.1 is required, installed under `/usr/local` (CMake
auto-detects via `find_package(OpenFHE)`).

```bash
cd he_cnn_cpp && mkdir -p build && cd build
cmake .. && cmake --build . -j
```

This produces nine binaries inside `build/`. The deployable set is a
client/server split:

* **`he_cnn_client_keygen`** — client-side (sk, pk, cryptocontext) into
  `../keys_client/`. Independent of the cloud's rotation keys; runs in
  under 1 GB of RAM.
* **`he_cnn_client_encrypt`** — encrypts one packed input image (32×32,
  32-channel layout) into a `.ct` ciphertext.
* **`he_cnn_keygen`** — mints rotation + bootstrap bundles
  into `../keys/` (`rot-cnn.bin`, `rot-bootstrap-16384.bin`,
  `rot-bootstrap-8192.bin`).
* **`he_cnn`** — server-side: encrypted inference end-to-end. Takes
  `--input=<in.ct>` / `--output=<out.ct>` and writes a per-run
  `<out>.timing.txt` next to the output.
* **`he_cnn_client_decrypt`** — decrypts the server-returned logits
  ciphertext to a text file the verifier reads.

Plus four dev/eval helpers built alongside:

* **`he_cnn_debug`** — block-by-block gates and per-op bisect tools used
  to verify each pipeline stage against the NumPy reference.
* **`he_cnn_batch_eval`** — single-process batch evaluator: keys load
  once, then encrypt + inference + decrypt run in a loop over an
  image range (used to populate the 10-image verification set).
* **`he_cnn_inference_bench`** / **`he_cnn_keygen_bench`** — timing
  harnesses for the inference and keygen phases.

C++ binaries are run **from `build/`** (the relative paths in
`constants.h` resolve from there).

## Quick start — reproduce encrypted inference

There are two ways to land at the same encrypted-inference result:

* **Flow A (recommended): use the shipped checkpoints.** Skip every
  PyTorch training step and start from packing the bundled
  `cnn_polynomial_chosen.pt`. Fastest path to a running encrypted
  inference.
* **Flow B: train from scratch.** Re-derive every checkpoint
  (≈ 10–15 min on a GPU), then continue at the same packing step
  Flow A starts from.

### Flow A — from shipped checkpoints to encrypted inference

The repository ships `cnn_relu_baseline.pt`, `cnn_polynomial_base.pt`,
and `cnn_polynomial_chosen.pt` (symlink to `cnn_polynomial_ft_deg27.pt`)
under `checkpoints/`. Start from packing.

**1. Export the chosen polynomial CNN's weights to `.npz`.** Reads
`cnn_polynomial_chosen.pt`; the degree is recovered from the
in-checkpoint Chebyshev-coef tensor, so no metrics JSON is needed.

```bash
python scripts/2_numpy_reference/export_weights_npz.py
```

**2. Pack weights, rotation indices, the 10 verification images, and
the per-image NumPy-reference logits** used by step 6's gate.

```bash
python scripts/3_packing/pack_weights.py
python scripts/3_packing/generate_rotation_indices.py
python scripts/3_packing/pack_inputs.py
python scripts/3_packing/generate_head_reference.py
```

**3. Client-side keygen (sk, pk, cryptocontext)** — one-time setup;
<1 GB RAM. Must run BEFORE `he_cnn_keygen` so it can adopt this
sk and derive its rotation + bootstrap keys against it. Running the
keygen first instead would produce a different sk, leaving the
rotation bundles incompatible with the client's pk/sk.

```bash
cd he_cnn_cpp/build
./he_cnn_client_keygen                     # writes ../keys_client/
```

**4. Rotation + bootstrap key generation**. Adopts the client's (cryptocontext, pk, sk) and mints rotation
bundles tied to that sk.

```bash
./he_cnn_keygen                            # all three phases in one process,
                                           # writes ../keys/{rot-cnn,rot-bootstrap-*}.bin
```

On a low-RAM host (< 32 GB), run each phase as its own invocation
instead — subprocess tear-down releases the bootstrap precomp tables
OpenFHE 1.5.1 can't free via the public API:

```bash
./he_cnn_keygen cnn
./he_cnn_keygen boot16384
./he_cnn_keygen boot8192
```

**5. Encrypted inference, image 0**.

```bash
./he_cnn_client_encrypt \
    --image=../../outputs/3_he_packed/inputs/img0000.npy \
    --out=../../outputs/3_he_packed/inputs/img0000_input.ct
./he_cnn \
    --input=../../outputs/3_he_packed/inputs/img0000_input.ct \
    --output=../../outputs/4_inference/img0000_logits.ct
./he_cnn_client_decrypt \
    --ciphertext=../../outputs/4_inference/img0000_logits.ct \
    --out=../../outputs/4_inference/img0000_logits.bin
```

**6. Verify the encrypted logits against the NumPy reference.**

```bash
cd ../..
python scripts/4_inference/verify_inference.py --img-idx 0
```

For batch evaluation over many images (e.g. the 10-image verification
set), `he_cnn_batch_eval` keeps the keys resident and loops in one
process — same primitives, no per-image subprocess overhead:

```bash
cd he_cnn_cpp/build
./he_cnn_batch_eval --range=0:10           # writes img{0000..0009}_logits.bin
```

### Flow B — train from scratch, then continue with Flow A

Run these PyTorch steps first; they regenerate the same checkpoints the
repo currently ships under `checkpoints/`. Once done, resume at Flow A
step 1.

**1. Train the baseline CNN**. Writes
`checkpoints/cnn_relu_baseline.pt`.

```bash
python scripts/0_baseline/train_baseline.py
```

**2. Export reference weights and verify the rebuild.** `verify_baseline.py`
passes if the rebuild matches within 1e-6.

```bash
python scripts/0_baseline/export_baseline.py
python scripts/0_baseline/verify_baseline.py
```

**3. Profile per-layer pre-activation ranges**, which informs the
polynomial-input scale.

```bash
python scripts/0_baseline/profile_activation_ranges.py
```

**4. Build the polynomial CNN from baseline weights** — deterministic
BN-fold + per-layer scale-fold + Chebyshev ReLU swap. No gradient
training; evaluates each candidate degree against the val target. Writes
`checkpoints/cnn_polynomial_base.pt`.

```bash
python scripts/1_polynomial/train_polynomial.py --degrees 27 --margin 1.1
```

**5. Knowledge-distillation + CE fine-tune of the degree-27 cell.** This
is the actual gradient-based training step. Writes
`checkpoints/cnn_polynomial_ft_deg27.pt` — point `cnn_polynomial_chosen.pt`
at it (the repo ships this as a symlink).

```bash
python scripts/1_polynomial/finetune_distillation.py --degree 27
```

## Repository layout

```
he_cnn/                  importable Python package
  data.py                medmnist dataloaders
  models/
    cnn_relu.py          baseline CNN (ReLU + BatchNorm)
    cnn_polynomial.py    polynomial CNN (Chebyshev ReLU on [-1, 1])
    poly_activation.py   ChebyshevReLUClenshaw module
  numpy_ref/
    forward.py           float64 NumPy forward pass (verification reference)

scripts/                 runnable entry points, grouped by pipeline stage
  0_baseline/            train_baseline / export_baseline / verify_baseline /
                         profile_activation_ranges
  1_polynomial/          train_polynomial / finetune_distillation
  2_numpy_reference/     verify_numpy_reference / export_weights_npz /
                         compute_reference_auc
  3_packing/             pack_weights / pack_inputs / generate_rotation_indices /
                         generate_block1_reference / generate_pool_reference /
                         generate_blocks_23_reference / generate_head_reference
  4_inference/           batch_inference / verify_inference /
                         aggregate_inference_results / compare_bisect_dumps
  5_bench/               bench_inference / bench_inference_report /
                         bench_client_keygen / measure_keygen_ram /
                         openfhe_primitives_report / experiment1_accuracy

he_cnn_cpp/              OpenFHE port
  src/
    main.cpp                       he_cnn (server-side encrypted inference)
    main_debug.cpp                 he_cnn_debug (per-stage gates + bisects)
    main_keygen.cpp                he_cnn_keygen (rotation + bootstrap bundles)
    main_client_keygen.cpp         he_cnn_client_keygen (sk, pk, cryptocontext)
    main_client_encrypt.cpp        he_cnn_client_encrypt
    main_client_decrypt.cpp        he_cnn_client_decrypt
    main_batch_eval.cpp            he_cnn_batch_eval (loop in one process)
    main_inference_bench.cpp       he_cnn_inference_bench
    main_keygen_bench.cpp          he_cnn_keygen_bench
    ckks/
      CkksContext.{h,cpp}          CKKS context + CNN primitives (conv-bn,
                                   activation, avgpool, gap, fc, bootstrap)
    cnn/
      pipeline.{h,cpp}             per-block forward-pass entry points
      conv.{h,cpp}                 conv-bn implementations
      pool.{h,cpp}                 avgpool / GAP
      head.{h,cpp}                 fully-connected head
      mask_patterns.{h,cpp}        quarter-mask + valid-position masks
      misc.{h,cpp}                 small helpers
    runners/
      inference.{h,cpp}            do_inference (production runner)
      keygen.{h,cpp}               do_keygen (three-phase keygen)
      gates.{h,cpp}                do_gate_* (debug-binary gate runners)
      common.h                     load_for_inference (resident-key init)
    verify/
      gates.{h,cpp}                debug-binary gate dispatchers
      bisects.{h,cpp}              per-op bisect runners
      gate_helpers.{h,cpp}         tolerance + reference loaders
    common/
      constants.h                  on-disk paths + per-block ciphertext layout
      op_profiler.{h,cpp}          CKKS-primitive profiler
      utils.h                      .bin / .npy loaders
  CMakeLists.txt
  build/                           (cmake output — gitignored)
  keys/                            server rotation + bootstrap bundles (gitignored)
  keys_client/                     client sk + pk + cryptocontext (gitignored)

checkpoints/             PyTorch .pt files
  cnn_relu_baseline.pt
  cnn_polynomial_base.pt
  cnn_polynomial_chosen.pt

outputs/                 generated artifacts (gitignored), mirrors scripts/ layout
  0_baseline/            weights.npz, reference logits, activation_ranges.json
  1_polynomial_training/ training_metrics.json + plots
  1_finetuning/          per-cell KD-finetune metrics
  2_numpy_reference/     weights.npz, verification_metrics.json
  3_he_packed/           {weights, inputs, rotations, chebyshev_coefficients.bin}
  4_he_intermediate/     split-process intermediate ciphertexts
  4_he_bisect/           per-op decrypt dumps (debug binary only)
  4_he_ciphertexts/      client/server-split encrypt → infer → decrypt staging
  4_inference/           per-image logits, timings, verification JSON
  5_bench/               inference + keygen timing JSON
  5_measurements/        keygen RSS samples
  5_experiments/         experiment1_accuracy.json
  5_reports/             openfhe_primitives_report and similar
```

## Notes

* The CKKS packing and the convolution / batch-norm fusion are adapted
  from Rovida & Leporati, *LowMemoryFHEResNet20* (2024).