# ECAPA-TDNN vs EdgeSV / TinySV — what is shared and what differs

Reference for the *Electronics* paper's methods section, and for tracking
which differences could explain an unexpected result.

---

## 1. Shared — identical by construction

These come from `sv_common.py` and are byte-for-byte the same code path for all
five models. None of them can explain a difference in EER.

| Item | Value |
|---|---|
| Corpus | LibriSpeech `train-clean-100` (train), `test-clean` (eval) |
| Speakers / utterances | `cfg.MAX_SPEAKERS` = 200, `MAX_UTTS_PER_SPEAKER` = 50 |
| Front end | 13 MFCC, `n_fft` 400, `hop` 160, 40 mels, 80 frames (~0.8 s) |
| Normalisation | per-coefficient, TRAIN statistics only |
| Train/val split | `train_test_split(test_size=0.2, stratify=labels, seed=42)` |
| Embedding dim | `cfg.EMBEDDING_DIM` = 64 |
| Loss | `SparseCategoricalCrossentropy(from_logits=True)` |
| ArcFace head | `ArcFaceLayer(scale=30.0, margin=0.35)` |
| Optimiser | `Adam(lr=5e-4, weight_decay=1e-4)` |
| Batch size | 64 |
| Scoring | L2-normalised embeddings, `best_match_score` = max cosine |
| Eval protocol | `evaluate_full_table4`, n = 1/8/16, `eer_on_test`, 40 test speakers |

---

## 2. Deliberate architectural difference — this is the experiment

| | EdgeSV | TinySV | ECAPA-TDNN |
|---|---|---|---|
| Topology | 1D CNN | 2D CNN | SE-Res2Net + ASP |
| Params | ~20 K | ~24 K | 0.53 M / 1.58 M / 5.25 M |
| Pooling | GlobalAveragePooling1D | Flatten | Attentive Statistics Pooling |
| Input rank | 3 `(N,80,13)` | 4 `(N,80,13,1)` | 3 `(N,80,13)` |

---

## 3. Deviations that are NOT architecture — track these

### 3.1 Model selection criterion — **the big one**

| Model | Selected on |
|---|---|
| EdgeSV, TinySV (original thesis runs) | closed-set `val_loss`, **last-epoch weights returned** |
| ECAPA (first attempt, 17.6 %) | closed-set `val_loss`, best-epoch weights |
| ECAPA (current) | **open-set EER** on 40 speaker-disjoint holdout speakers |

`split_and_normalize` stratifies by label, so train and val share the same 200
speakers. `val_loss` therefore measures closed-set classification. In the
c256 run, training accuracy hit 0.996 by epoch 7 and training loss reached
0.0094 by epoch 29 — the model had memorised all 200 speakers — yet best
`val_loss` was recorded at epoch 31, deep into that memorised regime.
Selecting there gave 17.6 % EER on unseen speakers.

`split_openset()` + `select_on='eer'` fixes this. **This is now a difference
between ECAPA and the EdgeSV/TinySV numbers currently in the thesis** — if the
paper reports all five, either re-select all five the same way or state the
difference explicitly.

### 3.1b Training speaker count — **parity bug, introduced by split_openset**

| Model | Training speakers |
|---|---|
| EdgeSV, TinySV | 200 |
| ECAPA (sweep of 2026-08-20) | **160** |

`cfg.MAX_SPEAKERS = 200` and `split_openset(n_holdout_speakers=40)` takes the
holdout OUT of those 200. ECAPA therefore trained on 160 identities against
EdgeSV's 200 — a 20% cut applied to only one model in the comparison. For
metric learning the number of distinct identities matters more than the number
of utterances per identity.

FIX: `cfg.MAX_SPEAKERS = 251` (all of train-clean-100), holdout 51, train on
200. Requires one cache rebuild. **Any ECAPA number produced before this fix
is not comparable to EdgeSV/TinySV.**

### 3.2 Regularisation

| Model | Regularisation |
|---|---|
| EdgeSV | `Dropout(0.1)` before embedding |
| TinySV | `GaussianNoise(0.05)` + `Dropout(0.5)` |
| ECAPA v1 | none |
| ECAPA (current) | `Dropout(0.2)` before embedding |

The ECAPA paper uses no dropout, but it trains on VoxCeleb2 (5,994 speakers,
1.09 M utterances, MUSAN + RIR augmentation) where memorisation is not a
risk. Copying "no dropout" onto 8 K utterances was the wrong call.

### 3.3 Learning-rate schedule

| Model | Schedule |
|---|---|
| EdgeSV (1D + ArcFace) | cosine decay (`cosine_lr=True`) |
| TinySV (2D + Softmax) | `ReduceLROnPlateau(factor=0.5, patience=7)` |
| 2D + ArcFace | none (`cosine_lr=False`) |
| ECAPA (current) | cosine decay |

### 3.4 Epoch budget

EdgeSV/TinySV: `EPOCHS=200`, `PATIENCE=15`.
ECAPA: `epochs=120`, `patience=15`. Both early-stop well before the cap.

### 3.5 Training-loop execution

All ArcFace models now share the `@tf.function`-compiled
`_train_arcface_loop`. Graph vs eager execution does not change results, but
the **best-weights restore does**: the original loop saved the best checkpoint
to disk and returned the *live* (final-epoch) model. Any EdgeSV / TinySV
ArcFace number produced before that fix used last-epoch weights.

---

## 4. Deviations from the published ECAPA-TDNN — forced by pipeline parity

Shared with all five models, so they do not bias the comparison. They do
explain why a from-scratch ECAPA here cannot approach its published 0.9 % EER,
and they belong in the paper.

| | Desplanques et al. 2020 | Here |
|---|---|---|
| Training corpus | VoxCeleb2, 5,994 spk, 1.09 M utts | LibriSpeech-100, 200 spk, ~8 K utts |
| Features | 80-dim log-mel filterbank | 13-dim MFCC |
| Crop length | 2–3 s | 0.8 s (80 frames) |
| Embedding | 192-dim | 64-dim |
| Augmentation | MUSAN + RIR | none |
| ASP | global context | no global context |
| Scoring | cosine + AS-norm | cosine, no score norm |

**Ratio worth quoting:** the published model sees ~136× more utterances and
~30× more speakers than this pipeline provides.

---

## 5. Errors made and corrected during this work

Kept so results computed at each stage can be attributed correctly.

| # | Error | Effect | Status |
|---|---|---|---|
| 1 | Eager `_train_arcface_loop` | ~1.5 h / 31 epochs | fixed (`@tf.function`) |
| 2 | Returned last-epoch, not best | model up to `patience` epochs past best | fixed |
| 3 | `df['EER']` — column is `'eer'` | sweep crashed after first width; only c128 visible | fixed |
| 4 | `scale=4`, `mfa=2×C`, `dropout=0.2` as speed defaults | reduced capacity on the upper-bound model; produced 14.8 % at c128 | reverted to paper values |
| 5 | Reordered Res2Net to conv→BN→ReLU | deviation from SpeechBrain's `TDNNBlock` (conv→ReLU→BN) | reverted |
| 6 | MFA had no BatchNorm | SpeechBrain's MFA is a `TDNNBlock` | fixed |
| 7 | Extra BN after embedding FC | SpeechBrain ends at `fc`; also made ArcFace/Softmax heads return different tensors | removed |
| 8 | `dropout=0.0` on 8 K utterances | no brake on memorisation | restored to 0.2 |
| 9 | Selecting on closed-set `val_loss` | selected a memorised checkpoint → 17.6 % | fixed (`select_on='eer'`) |
| 10 | `split_openset` took the holdout out of the 200 training speakers | ECAPA trained on 160 speakers vs EdgeSV's 200 | fixed (`MAX_SPEAKERS=251`, holdout 51) |
| 11 | Sweep picked the winning width by `eer_n1` | selection on the test set | fixed (selects on `holdout_eer`) |
| 12 | Cosine LR schedule computed over `max_epochs`=120 | runs stopped at 19–22 epochs, so LR decayed ~3 % and never annealed | fixed (`cosine_epochs`) |
| 13 | `lr=5e-4` | train accuracy 0.99 by epoch 5, before embedding geometry developed | lowered to 1e-4 |
| 14 | Full ArcFace margin from epoch 1 | aggressive at ~32 utts/speaker | margin warm-up over 10 epochs |
| 15 | BN `momentum=0.99` | best checkpoint ~500 steps in; train/infer embedding cosine measured 0.90 | lowered to 0.9 + optional recalibration |
| 16 | ASP attention was `Conv(activation='tanh')` | SpeechBrain is Conv → ReLU → BN → Tanh → Conv | fixed |

**Results produced under which conditions:**

- **14.8 % (c128)** — errors 4, 5, 6, 7, 8, 9 all active. Not interpretable.
- **17.6 % (c256)** — errors 8, 9 active; 4–7 fixed. Not interpretable as an
  upper bound; it is the EER of a checkpoint chosen by a closed-set criterion.
- **Sweep of 2026-08-20** (c64 16.1 %, c128 15.4 %, c256 15.5 %, c512 16.9 %,
  test n=1) — errors 10–16 active. ECAPA trained on 160 speakers vs EdgeSV's
  200, at 5e-4 with no LR annealing and no margin warm-up. Best holdout EER
  was c256 at 11.58 %. **Not comparable to EdgeSV.**
- Next run — all sixteen addressed.

### Capacity curve from that sweep (retain for the paper)

| channels | params | holdout EER | test EER n=1 | n=16 |
|---|---|---|---|---|
| 64 | 199 K | 13.09 % | 16.12 % | 8.94 % |
| 128 | 528 K | 12.45 % | 15.43 % | 10.48 % |
| 256 | 1.58 M | 11.58 % | 15.47 % | 8.77 % |
| 512 | 5.25 M | 11.63 % | 16.93 % | 9.54 % |

26x more parameters moves test EER by ~1.5 points, non-monotonically, with the
largest model worst. Even under the confounds above, this is evidence that
capacity is not the binding constraint in this data regime.
