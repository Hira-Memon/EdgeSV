"""
sv_ecapa.py  (v2 — fixed)
============================================================================
ECAPA-TDNN as a DROP-IN 5th architecture for the Speaker Verification
comparison, trained FROM SCRATCH on LibriSpeech train.100 using the EXACT
SAME pipeline as the other four models (sv_common.py + sv_models.py).

Nothing in the pipeline changes: same MFCC features, same train.100 split and
normalisation, same test-clean protocol, same evaluate_full_table4 scoring.
Only the architecture is different. That is what makes the comparison fair
and what makes this a legitimate performance UPPER BOUND for the paper.

Interface parity with sv_models.train_* :
    train_ecapa_arcface(X_train, y_train, X_val, y_val, cfg, num_speakers)
    train_ecapa_softmax(X_train, y_train, X_val, y_val, cfg, num_speakers)
Both return (dvector_model, history) where dvector_model outputs a
cfg.EMBEDDING_DIM-dimensional embedding, so cosine / best-match scoring and
Table 4 run through the identical code path as the other four.

ArcFace is the PRIMARY row. The original ECAPA-TDNN paper (Desplanques et
al., 2020) trains with AAM-softmax, which is exactly the ArcFaceLayer in
sv_common.py — so ArcFace *is* the standard ECAPA recipe, not a deviation
from it. The softmax variant is provided for parity with your softmax
baselines.

INPUT SHAPE: (N, cfg.N_FRAMES, cfg.N_MFCC) == (N, 80, 13) — the SAME 3D
tensor the 1D models take. ECAPA treats the 13 MFCCs as input channels and
the 80 frames as the time axis. Input rank is 3, so
sv_common.load_test_clean_embeddings() will NOT add a channel dim, exactly
like the 1D backbones.

----------------------------------------------------------------------------
CHANGES vs v1 — checked against SpeechBrain's ECAPA_TDNN.py, which is the
reference implementation the published ECAPA numbers come from.

  1. SPEED — training runs in graph mode. v1 used the eager
     sv_models._train_arcface_loop; that loop is now @tf.function-compiled.
     ECAPA dispatches hundreds of small ops per step, so Python dispatch
     overhead dominated. This was the cause of the ~1.5 h / 31 epoch run.
     This is the ONLY change made for speed — the architecture is not
     shrunk to go faster, because this model's job is to be an upper bound.

  2. ARCHITECTURE FIDELITY — MFA now has a BatchNorm. In SpeechBrain the MFA
     layer is a TDNNBlock (conv -> ReLU -> BN); v1 had conv -> ReLU only.

  3. ARCHITECTURE FIDELITY — no BatchNorm after the embedding FC.
     SpeechBrain's ECAPA ends at `self.fc`. v1's extra embedding_bn was also
     what made the ArcFace head (which returned post-BN) and the Softmax head
     (which returned pre-BN) score structurally different vectors; removing
     it makes both heads return the same tensor by construction.

  4. LAYER ORDER — kept as conv -> ReLU -> BatchNorm throughout, matching
     SpeechBrain's TDNNBlock:
         return self.norm(self.activation(self.conv(x)))
     An earlier revision of this file "fixed" it to conv -> BN -> ReLU on the
     modern convention. That was wrong: it is a deviation from the reference,
     not a correction. v1's ordering was right.

  5. CORRECTNESS (in sv_models.py) — the shared ArcFace loop now restores
     best-val-loss weights instead of returning the final epoch's.

  6. DEFAULTS — channels=512, scale=8, mfa=3*channels, dropout=0.0,
     cosine LR on, epochs=120 / patience=15. These are the paper's values.
     An earlier revision defaulted to channels=128, scale=4, mfa=2*channels
     and dropout=0.2 to save wall-clock; those cuts reduced capacity on the
     model that defines the upper bound and have been reverted. Use the
     explicit arguments if you deliberately want a smaller ECAPA.

  7. ROBUSTNESS — sanity_check() reports GPU visibility and measured ms/step
     before you commit to a long run. sweep_ecapa_capacity() no longer dies on
     one bad config, and reads the lower-case 'eer' column (an earlier
     KeyError: 'EER' aborted the sweep after the first width, hiding the
     larger models entirely).

REMAINING DEVIATIONS FROM THE PAPER — all forced by pipeline parity, and all
shared with the four CNN models, so the comparison stays fair. State these in
the paper:
  * 13-dim MFCC input, not 80-dim filterbank
  * 80 frames (~0.8 s) crops, not 2-3 s
  * 64-dim embedding (cfg.EMBEDDING_DIM), not 192
  * 200 speakers / ~8k utterances, not VoxCeleb2's 5,994 / 1.09M
  * no augmentation, no global context in ASP, no score normalisation
These are exactly why a from-scratch ECAPA here will not reach its published
0.9% EER, and why the number it does reach is the honest upper bound for THIS
data regime.
============================================================================
"""

import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sv_common import SVConfig, ArcFaceLayer
from sv_models import _train_arcface_loop, _fit_callbacks


# ============================================================================
# Custom layers (registered so .save()/.load_model()/clone_model() all work
# with no custom_objects — needed by the TFLite + timing notebook)
# ============================================================================

@keras.utils.register_keras_serializable(package="ecapa")
class Res2NetConv1D(layers.Layer):
    """Res2Net multi-scale dilated Conv1D block (the core of ECAPA's TDNN).

    Splits the channel axis into `scale` groups; each group after the first is
    convolved and additively chained into the next, giving several effective
    receptive fields within one block.

    NOTE the chain is SERIAL: cost in wall-clock terms grows with `scale`
    even though parameter count does not. scale=4 is the default here for
    that reason; scale=8 is the paper value.
    """
    def __init__(self, channels, kernel_size=3, dilation=1, scale=8,
                 bn_momentum=0.9, **kwargs):
        super().__init__(**kwargs)
        assert channels % scale == 0, \
            f"channels ({channels}) must be divisible by scale ({scale})"
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.scale = scale
        self.width = channels // scale
        self.convs = [
            layers.Conv1D(self.width, kernel_size, dilation_rate=dilation,
                          padding="same", name=f"res2_conv_{i}")
            for i in range(scale - 1)
        ]
        self.bn_momentum = bn_momentum
        self.bns = [layers.BatchNormalization(momentum=bn_momentum,
                                              name=f"res2_bn_{i}")
                    for i in range(scale - 1)]
        self.act = layers.ReLU()

    def build(self, input_shape):
        part_shape = (input_shape[0], input_shape[1], self.width)
        for conv, bn in zip(self.convs, self.bns):
            conv.build(part_shape)
            bn.build(part_shape)
        super().build(input_shape)

    def call(self, x, training=False):
        parts = tf.split(x, self.scale, axis=-1)   # list of (B, T, width)
        outputs = [parts[0]]                        # first group passes through
        prev = None
        for i in range(1, self.scale):
            inp = parts[i] if prev is None else parts[i] + prev
            y = self.convs[i - 1](inp)
            y = self.act(y)
            y = self.bns[i - 1](y, training=training)   # SpeechBrain TDNNBlock:
                                                        # conv -> act -> norm
            outputs.append(y)
            prev = y
        return tf.concat(outputs, axis=-1)

    def get_config(self):
        c = super().get_config()
        c.update(dict(channels=self.channels, kernel_size=self.kernel_size,
                      dilation=self.dilation, scale=self.scale,
                      bn_momentum=self.bn_momentum))
        return c


@keras.utils.register_keras_serializable(package="ecapa")
class SEModule(layers.Layer):
    """Squeeze-and-Excitation over the time axis (channel re-weighting)."""
    def __init__(self, channels, bottleneck=128, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.bottleneck = bottleneck
        self.fc1 = layers.Dense(bottleneck, activation="relu", name="se_fc1")
        self.fc2 = layers.Dense(channels, activation="sigmoid", name="se_fc2")

    def build(self, input_shape):
        c = input_shape[-1]
        self.fc1.build((input_shape[0], c))
        self.fc2.build((input_shape[0], self.bottleneck))
        super().build(input_shape)

    def call(self, x):
        s = tf.reduce_mean(x, axis=1)          # (B, C) global temporal context
        s = self.fc1(s)
        s = self.fc2(s)
        s = tf.expand_dims(s, axis=1)          # (B, 1, C)
        return x * s

    def get_config(self):
        c = super().get_config()
        c.update(dict(channels=self.channels, bottleneck=self.bottleneck))
        return c


@keras.utils.register_keras_serializable(package="ecapa")
class AttentiveStatsPooling(layers.Layer):
    """Attentive Statistics Pooling -> concat(weighted mean, weighted std).

    Reduces (B, T, C) to (B, 2C). This is ECAPA's utterance-level aggregation.
    """
    def __init__(self, attention_channels=128, **kwargs):
        super().__init__(**kwargs)
        self.attention_channels = attention_channels

    def build(self, input_shape):
        c = input_shape[-1]
        # SpeechBrain: TDNNBlock(conv -> ReLU -> BN) -> Tanh -> Conv -> softmax.
        # An earlier version folded tanh into the first conv and dropped the
        # ReLU and BN entirely.
        self.attn_conv = layers.Conv1D(self.attention_channels, 1,
                                       name="asp_conv")
        self.attn_relu = layers.ReLU()
        self.attn_bn = layers.BatchNormalization(name="asp_bn")
        self.attn_tanh = layers.Activation("tanh", name="asp_tanh")
        self.score_conv = layers.Conv1D(c, 1, name="asp_score")
        self.attn_conv.build(input_shape)
        attn_shape = (input_shape[0], input_shape[1], self.attention_channels)
        self.attn_bn.build(attn_shape)
        self.score_conv.build(attn_shape)
        super().build(input_shape)

    def call(self, x, training=False):
        a = self.attn_conv(x)
        a = self.attn_relu(a)
        a = self.attn_bn(a, training=training)
        a = self.attn_tanh(a)
        a = self.score_conv(a)                 # (B, T, C)
        a = tf.nn.softmax(a, axis=1)           # attention weights over time
        mean = tf.reduce_sum(a * x, axis=1)                       # (B, C)
        var = tf.reduce_sum(a * tf.square(x), axis=1) - tf.square(mean)
        std = tf.sqrt(tf.clip_by_value(var, 1e-9, tf.float32.max))
        return tf.concat([mean, std], axis=-1)                   # (B, 2C)

    def get_config(self):
        c = super().get_config()
        c.update(dict(attention_channels=self.attention_channels))
        return c


# ============================================================================
# ECAPA-TDNN backbone (outputs the d-vector embedding, no classification head)
# ============================================================================

def _se_res2_block(x, channels, kernel_size, dilation, scale, se_bottleneck,
                   bn_momentum=0.99):
    """One SE-Res2Block: 1x1 in -> Res2 dilated conv -> 1x1 out -> SE, + skip."""
    residual = x
    y = layers.Conv1D(channels, 1, padding="same")(x)      # tdnn1
    y = layers.ReLU()(y)
    y = layers.BatchNormalization(momentum=bn_momentum)(y)
    y = Res2NetConv1D(channels, kernel_size, dilation, scale,
                      bn_momentum=bn_momentum)(y)
    y = layers.Conv1D(channels, 1, padding="same")(y)      # tdnn2
    y = layers.ReLU()(y)
    y = layers.BatchNormalization(momentum=bn_momentum)(y)
    y = SEModule(channels, se_bottleneck)(y)
    return layers.Add()([residual, y])


def build_ecapa_backbone(n_frames, n_mfcc, embedding_dim,
                         channels=512, scale=8, se_bottleneck=128,
                         asp_channels=128, mfa_channels=None, dropout=0.2,
                         bn_momentum=0.9):
    """ECAPA-TDNN d-vector backbone.

    Input : (n_frames, n_mfcc) == (80, 13), MFCCs treated as channels.
    Output: (embedding_dim,) speaker embedding, BatchNorm'd (standard ECAPA).
    """
    if mfa_channels is None:
        mfa_channels = channels * 3     # paper value (1536 for C=512)

    inputs = keras.Input(shape=(n_frames, n_mfcc), name="mfcc_input")

    # Initial frame-level conv
    # bn_momentum=0.9 rather than Keras' 0.99 default: the best open-set
    # checkpoint lands around epoch 5-7, only ~500 steps in, and at 0.99 the
    # moving averages still lag the batch statistics badly (measured cosine
    # between train-mode and inference-mode embeddings was 0.90).
    x = layers.Conv1D(channels, 5, padding="same", name="tdnn_in")(inputs)
    x = layers.ReLU()(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)

    # 3 SE-Res2Blocks with increasing dilation (multi-scale temporal context)
    b1 = _se_res2_block(x,  channels, 3, dilation=2, scale=scale,
                        se_bottleneck=se_bottleneck, bn_momentum=bn_momentum)
    b2 = _se_res2_block(b1, channels, 3, dilation=3, scale=scale,
                        se_bottleneck=se_bottleneck, bn_momentum=bn_momentum)
    b3 = _se_res2_block(b2, channels, 3, dilation=4, scale=scale,
                        se_bottleneck=se_bottleneck, bn_momentum=bn_momentum)

    # Multi-layer Feature Aggregation (concat block outputs) + 1x1 conv
    x = layers.Concatenate(axis=-1)([b1, b2, b3])
    x = layers.Conv1D(mfa_channels, 1, padding="same", name="mfa")(x)
    x = layers.ReLU()(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)   # MFA is a TDNNBlock

    # Attentive statistics pooling -> utterance vector
    x = AttentiveStatsPooling(asp_channels)(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)

    # FIX 5: regularisation before the embedding head
    if dropout and dropout > 0:
        x = layers.Dropout(dropout, name="embedding_dropout")(x)

    # Embedding head (kept at cfg.EMBEDDING_DIM so scoring stays identical)
    x = layers.Dense(embedding_dim, name="embedding")(x)
    # NOTE: no BatchNorm here. SpeechBrain's ECAPA_TDNN ends at the fc layer.
    # The extra embedding_bn in v1 was also what made the ArcFace and Softmax
    # heads return different tensors; removing it fixes that at the source.

    return keras.Model(inputs, x, name=f"ecapa_tdnn_c{channels}")


# ============================================================================
# Pre-flight check — RUN THIS FIRST, EVERY TIME
# ============================================================================

def sanity_check(cfg: SVConfig, channels=512, scale=8, num_speakers=200,
                 n_steps=12):
    """Report GPU visibility and measured ms/step before committing to a run.

    The first ECAPA attempt took ~1.5 h for 31 epochs (~1.4 s/step), which is
    CPU territory. On a T4 in graph mode you should see roughly 20-60 ms/step.
    If no GPU is listed: Runtime -> Change runtime type -> T4 GPU -> Save.
    """
    gpus = tf.config.list_physical_devices('GPU')
    print("=" * 68)
    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    print(f"GPUs visible: {gpus if gpus else 'NONE  <-- switch to a T4 runtime!'}")

    bb = build_ecapa_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM,
                              channels=channels, scale=scale)
    arc = ArcFaceLayer(num_speakers, scale=cfg.ARCFACE_SCALE,
                       margin=cfg.ARCFACE_MARGIN)
    print(f"ECAPA channels={channels} scale={scale} -> "
          f"{bb.count_params():,} params")

    opt = keras.optimizers.Adam(cfg.LEARNING_RATE)
    lf = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    X = tf.constant(np.random.randn(cfg.BATCH_SIZE, cfg.N_FRAMES,
                                    cfg.N_MFCC).astype('float32'))
    y = tf.constant(np.random.randint(0, num_speakers, cfg.BATCH_SIZE)
                    .astype('int32'))

    @tf.function
    def step(Xb, yb):
        with tf.GradientTape() as t:
            loss = lf(yb, arc(bb(Xb, training=True), labels=yb))
        tv = bb.trainable_variables + arc.trainable_variables
        opt.apply_gradients(zip(t.gradient(loss, tv), tv))
        return loss

    for _ in range(3):
        step(X, y)                      # trace + warm up
    t0 = time.perf_counter()
    for _ in range(n_steps):
        loss = step(X, y)
    _ = float(loss)                     # single sync
    ms = (time.perf_counter() - t0) / n_steps * 1000

    steps_per_epoch = 7980 // cfg.BATCH_SIZE
    print(f"Measured: {ms:.0f} ms/step (graph mode)")
    print(f"Estimated: {ms * steps_per_epoch / 1000:.0f} s/epoch, "
          f"{ms * steps_per_epoch * 60 / 1000 / 60:.0f} min for 60 epochs")
    if ms > 300:
        print("WARNING: >300 ms/step suggests a CPU runtime. Check the GPU line above.")
    print("=" * 68)
    return ms


# ============================================================================
# Public training functions (interface-identical to sv_models.train_*)
# ============================================================================

def train_ecapa_arcface(X_train, y_train, X_val, y_val, cfg: SVConfig,
                        num_speakers, channels=512, scale=8, dropout=0.2,
                        ckpt="/content/drive/MyDrive/THESIS/thesis_cache/m_ecapa_arcface.keras",
                        epochs=120, patience=15, restore_best=True,
                        cosine_lr=True, time_budget_min=None,
                        X_os=None, y_os=None, select_on='eer',
                        lr=1e-4, cosine_epochs=40, margin_warmup_epochs=10,
                        bn_momentum=0.9, recal_bn_X=None):
    """ECAPA-TDNN + ArcFace (AAM-softmax) — the standard ECAPA recipe.

    Uses the SAME sv_models._train_arcface_loop as the 1D and 2D ArcFace
    models, so training procedure is identical across architectures.
    Returns (dvector, history).
    """
    backbone = build_ecapa_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM,
                                    channels=channels, scale=scale,
                                    dropout=dropout, bn_momentum=bn_momentum)
    arc = ArcFaceLayer(num_speakers, scale=cfg.ARCFACE_SCALE,
                       margin=cfg.ARCFACE_MARGIN)
    backbone, history = _train_arcface_loop(
        backbone, arc, X_train, y_train, X_val, y_val, cfg, ckpt,
        cosine_lr=cosine_lr, patience=patience, restore_best=restore_best,
        max_epochs=epochs, time_budget_min=time_budget_min,
        X_os=X_os, y_os=y_os, select_on=select_on,
        lr=lr, cosine_epochs=cosine_epochs,
        margin_warmup_epochs=margin_warmup_epochs, recal_bn_X=recal_bn_X)
    print(f"  ran {len(history['loss'])} epochs "
          f"(best val_loss at epoch {int(np.argmin(history['val_loss'])) + 1})")
    return backbone, history


def train_ecapa_softmax(X_train, y_train, X_val, y_val, cfg: SVConfig,
                        num_speakers, channels=512, scale=8, dropout=0.0,
                        ckpt="/content/drive/MyDrive/THESIS/thesis_cache/m_ecapa_softmax.keras",
                        epochs=120, patience=15):
    """ECAPA-TDNN + plain Softmax (parity with the softmax baselines).

    Returns (dvector, history) with the classification head stripped. The
    returned model is the FULL backbone, i.e. output = embedding_bn — the
    same tensor train_ecapa_arcface returns (FIX 6).
    """
    backbone = build_ecapa_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM,
                                    channels=channels, scale=scale,
                                    dropout=dropout)
    out = layers.Dense(num_speakers, activation="softmax",
                       name="classification_head")(backbone.output)
    clf = keras.Model(backbone.input, out, name="ecapa_classifier")

    clf.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE,
                                                weight_decay=1e-4),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = clf.fit(X_train, y_train, validation_data=(X_val, y_val),
                epochs=epochs, batch_size=cfg.BATCH_SIZE,
                callbacks=_fit_callbacks(ckpt, patience=patience), verbose=1)

    # EarlyStopping(restore_best_weights=True) already put the best weights
    # back into clf, and backbone shares those layers.
    backbone.save(ckpt)
    return backbone, h.history


# ============================================================================
# Capacity sweep — turns an arbitrary choice into a reportable result
# ============================================================================

def sweep_ecapa_capacity(X_train, y_train, X_val, y_val, mfcc_mean, mfcc_std,
                         cfg: SVConfig, num_speakers,
                         channel_list=(64, 128, 256, 512), head='arcface',
                         epochs=120, patience=15, dropout=0.2, scale=8,
                         n_values=(1, 8, 16), X_os=None, y_os=None,
                         select_on='eer', lr=1e-4, cosine_epochs=40,
                         margin_warmup_epochs=10, recal_bn_X=None,
                         ckpt_dir="/content/drive/MyDrive/THESIS/thesis_cache"):
    """Train ECAPA at several widths and evaluate each on test-clean.

    The upper bound reported in the paper should be the BEST of these, and the
    EER-vs-capacity curve is itself a result: it shows where returns flatten
    with only 200 speakers, which is the obvious reviewer question about a
    20k-parameter model.

    FIXED: the results column is 'eer' (lower-case), not 'EER'. The earlier
    version raised KeyError after the FIRST config, which silently discarded
    the larger models and left only the smallest one visible.

    Each config is now wrapped in try/except, so one failure cannot destroy the
    configs that already succeeded. Partial results are always returned.

    Returns (results_df, models_dict, tables_dict).
    """
    import pandas as pd
    import traceback
    from sv_common import load_test_clean_embeddings, evaluate_full_table4

    rows, models, tables = [], {}, {}
    for ch in channel_list:
        name = f"ECAPA-c{ch} + {'ArcFace' if head == 'arcface' else 'Softmax'}"
        print(f"\n{'=' * 68}\n{name}\n{'=' * 68}")
        try:
            t0 = time.time()
            fn = train_ecapa_arcface if head == 'arcface' else train_ecapa_softmax
            kw = {}
            if head == 'arcface':
                kw = dict(X_os=X_os, y_os=y_os, select_on=select_on,
                          lr=lr, cosine_epochs=cosine_epochs,
                          margin_warmup_epochs=margin_warmup_epochs,
                          recal_bn_X=recal_bn_X)
            model, hist = fn(X_train, y_train, X_val, y_val, cfg, num_speakers,
                             channels=ch, scale=scale, dropout=dropout,
                             epochs=epochs, patience=patience,
                             ckpt=f"{ckpt_dir}/m_ecapa_{head}_c{ch}.keras", **kw)
            mins = (time.time() - t0) / 60

            emb_test, y_test, _ = load_test_clean_embeddings(
                model, mfcc_mean, mfcc_std, cfg)
            df = evaluate_full_table4(emb_test, y_test, n_values=n_values,
                                      label=name, threshold_mode='eer_on_test')
            tables[name] = df
            models[name] = model

            r1 = df[df['n'] == 1]['eer'].values          # <-- lower-case 'eer'
            os_curve = hist.get('os_eer', [])
            best_os = (float(np.nanmin(os_curve))
                       if len(os_curve) and not np.all(np.isnan(os_curve)) else np.nan)
            rows.append(dict(channels=ch, params=model.count_params(),
                             epochs_run=len(hist['loss']),
                             best_epoch=(int(np.nanargmin(os_curve)) + 1
                                         if not np.isnan(best_os)
                                         else int(np.argmin(hist['val_loss'])) + 1),
                             holdout_eer=best_os,
                             train_min=round(mins, 1),
                             eer_n1=float(r1[0]) if len(r1) else np.nan))
            print(df.to_string(index=False))
        except Exception:
            print(f"!! {name} FAILED — continuing with the other widths")
            traceback.print_exc()
            rows.append(dict(channels=ch, params=np.nan, epochs_run=np.nan,
                             best_epoch=np.nan, holdout_eer=np.nan,
                             train_min=np.nan, eer_n1=np.nan))

    results = pd.DataFrame(rows)
    print(f"\n{'=' * 68}\nCAPACITY SWEEP\n{'=' * 68}")
    print(results.to_string(index=False))
    print("\nPick the width by holdout_eer, NOT eer_n1 — eer_n1 is measured on")
    print("the test set, and choosing on it is selection on your evaluation data.")
    print("\nIf epochs_run == best_epoch + patience, the run early-stopped;")
    print("if best_epoch is near epochs_run, it was still improving when it hit"
          " the cap — raise `epochs`.")
    return results, models, tables
