# Refactoring the four SV notebooks around `sv_common.py`

## What changed

Cells 0–6 of all four notebooks (config, MFCC extraction, dataset load/cache,
train/val split + normalisation) were **near-identical copies**. They now live
once in `sv_common.py`. The evaluation logic (`cosine_sim`, `best_match_score`,
per-speaker EER) was also duplicated and is now shared — and extended to compute
the full Table 4 (Accuracy, F1, EER, AUC).

Each notebook now keeps only what is genuinely unique to it:
its **model-building cell** and its **training cell**.

## Setup (do once)

Upload `sv_common.py` to your Colab working dir (or `/content/drive/MyDrive/`),
then at the top of every notebook:

```python
!pip install -q datasets soundfile librosa scikit-learn
from google.colab import drive
drive.mount('/content/drive')

import sys; sys.path.append('/content/drive/MyDrive')   # if you put it there
from sv_common import *

cfg = SVConfig()          # defaults already match your notebooks
cfg.seed_everything()
```

## Shared pipeline (replaces old cells 2–6 in ALL four notebooks)

```python
features, labels, speaker_ids = load_or_build_dataset(cfg)
X_train, X_val, y_train, y_val, mfcc_mean, mfcc_std = split_and_normalize(
    features, labels, cfg)
NUM_SPEAKERS = len(speaker_ids)
```

That's it — the same three lines in every notebook.

---

## Per-notebook: what stays unique

### 1D_ArcFace
- **Model cell** keeps `build_embedding_model(...)` + the `ArcFaceLayer` head.
  (The layer itself now comes from `sv_common`; delete the local copy.)
- **Train cell** keeps your custom GradientTape loop.
- 1D models take input `(N, N_FRAMES, N_MFCC)` — no channel dim.

### 1D_CNN_Classifier (1D + Softmax)
- Same as above but a plain Dense softmax head instead of ArcFace.

### tinySV_retrain (2D + Softmax)
- **Model cell** keeps the 2D CNN backbone.
- 2D models need the channel dim: `X_train_4d = X_train[..., np.newaxis]`.

### tinySV_with_ArcFace_retrain (2D + ArcFace)
- 2D backbone + shared `ArcFaceLayer`. Needs the `[..., np.newaxis]` reshape too.

---

## Evaluation (replaces the duplicated eval cells in all four)

After training, get the d-vector model (strip the classification head if needed),
then:

```python
# emb_test, y_test from test-clean (unseen speakers)
emb_test, y_test, n_spk = load_test_clean_embeddings(
    dvector_model, mfcc_mean, mfcc_std, cfg)

# Full Table 4 for this model (n=64 omitted: test-clean has ~8 utts/speaker)
df = evaluate_full_table4(emb_test, y_test, n_values=(1, 8, 16),
                          label="1D + ArcFace")
df.to_csv('/content/drive/MyDrive/thesis_cache/table4_1d_arcface.csv', index=False)
```

Run that in each notebook (changing the `label`), then in ANY notebook combine:

```python
import pandas as pd
base = '/content/drive/MyDrive/thesis_cache/'
named = {
  "1D + ArcFace":      pd.read_csv(base+'table4_1d_arcface.csv'),
  "1D + Softmax":      pd.read_csv(base+'table4_1d_softmax.csv'),
  "TinySV + Softmax":  pd.read_csv(base+'table4_tinysv_softmax.csv'),
  "TinySV + ArcFace":  pd.read_csv(base+'table4_tinysv_arcface.csv'),
}
combined = combine_table4(named)
print(combined.to_string(index=False))
combined.to_csv(base+'table4_combined.csv', index=False)
```

---

## Inference time — Colab CPU (both architectures)

For a fair relative comparison, time the **float32** models on CPU.
Mind the input shape difference (1D vs 2D):

```python
# 1D model: input is (N_FRAMES, N_MFCC)
benchmark_inference_cpu(dvector_model_1d, input_shape=(cfg.N_FRAMES, cfg.N_MFCC),
                        label="1D CNN (CPU)")

# 2D model: input is (N_FRAMES, N_MFCC, 1)
benchmark_inference_cpu(dvector_model_2d, input_shape=(cfg.N_FRAMES, cfg.N_MFCC, 1),
                        label="2D CNN / TinySV (CPU)")
```

Reports mean / std / p50 / p95 ms over 200 runs after warmup. Run both in the
same session so they share hardware, then quote the means side by side.

---

## Inference time — on the Nicla Voice (device)

Only the quantised **1D** model is deployed on the board, so device timing is
measured there. The 2D / TinySV model is too large for the nRF52832's 64 KB RAM
(recall ~392 KB on the PSoC 6), so its device time is reported as
**"not deployable on this MCU"** — which is itself evidence for the thesis.

Add `micros()` around the inference call in `speaker_verification.ino`:

```cpp
unsigned long t0 = micros();
bool ok = run_embedding_inference();   // your existing MFCC->embedding call
unsigned long dt = micros() - t0;
Serial.print("Inference time (us): ");
Serial.println(dt);
```

Run ~50 verifications, average the printed microseconds, convert to ms.
That single number is your on-device inference time for the 1D model.
