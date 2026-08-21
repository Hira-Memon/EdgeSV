"""
sv_ecapa.py
============================================================================
ECAPA-TDNN as a DROP-IN 5th architecture for the Speaker Verification
comparison, using the EXACT SAME pipeline as the other four models
(sv_common.py + sv_models.py). Nothing in the pipeline changes: same MFCC
features, same train.100 split + normalisation, same test-clean protocol,
same evaluate_full_table4 scoring. Only the model is different.

Interface parity with sv_models.train_* :
    train_ecapa_arcface(X_train, y_train, X_val, y_val, cfg, num_speakers)
    train_ecapa_softmax(X_train, y_train, X_val, y_val, cfg, num_speakers)
Both return (dvector_model, history) where dvector_model outputs a
cfg.EMBEDDING_DIM-dimensional embedding — so cosine/best-match scoring and
Table 4 are byte-for-byte the same code path as the other four.

INPUT SHAPE: (N, cfg.N_FRAMES, cfg.N_MFCC) == (N, 80, 13), i.e. the SAME 3D
tensor the 1D models take. ECAPA treats the 13 MFCCs as input channels and
the 80 frames as the time axis. Because input rank is 3 (not 4),
sv_common.load_test_clean_embeddings() will NOT add a channel dim — exactly
like the 1D backbones.

CAPACITY KNOB: `channels` controls the width of the SE-Res2 blocks and is the
ONE thing that decides whether this is a "tiny" ECAPA or a paper-scale one:
    channels=128  -> tiny  (closest in size to your CNN baselines)
    channels=256  -> small (default; sensible for 200 spk / ~8k utts)
    channels=512  -> paper-scale ECAPA-TDNN (Desplanques et al., 2020)
Embedding dim stays cfg.EMBEDDING_DIM (64) regardless, to keep scoring static.
============================================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sv_common import SVConfig, ArcFaceLayer
from sv_models import _train_arcface_loop, _fit_callbacks


# ============================================================================
# Custom layers (registered so .save()/.load_model()/clone_model() all work
# with no custom_objects needed — important for the TFLite + timing notebook)
# ============================================================================

@keras.utils.register_keras_serializable(package="ecapa")
class Res2NetConv1D(layers.Layer):
    """Res2Net multi-scale dilated Conv1D block (the core of ECAPA's TDNN).

    Splits the channel axis into `scale` groups; each group (after the first)
    is convolved and additively chained into the next group, giving multiple
    effective receptive fields within one block. All ops (split/concat/conv)
    are TFLite-friendly.
    """
    def __init__(self, channels, kernel_size=3, dilation=1, scale=8, **kwargs):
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
        self.bns = [layers.BatchNormalization(name=f"res2_bn_{i}")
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
            y = self.bns[i - 1](y, training=training)
            outputs.append(y)
            prev = y
        return tf.concat(outputs, axis=-1)

    def get_config(self):
        c = super().get_config()
        c.update(dict(channels=self.channels, kernel_size=self.kernel_size,
                      dilation=self.dilation, scale=self.scale))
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
        self.tanh_conv = layers.Conv1D(self.attention_channels, 1,
                                       activation="tanh", name="asp_tanh")
        self.score_conv = layers.Conv1D(c, 1, name="asp_score")

    def call(self, x):
        a = self.tanh_conv(x)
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

def _se_res2_block(x, channels, kernel_size, dilation, scale, se_bottleneck):
    """One SE-Res2Block: 1x1 in -> Res2 dilated conv -> 1x1 out -> SE, + skip."""
    residual = x
    y = layers.Conv1D(channels, 1, padding="same")(x)
    y = layers.ReLU()(y)
    y = layers.BatchNormalization()(y)
    y = Res2NetConv1D(channels, kernel_size, dilation, scale)(y)
    y = layers.Conv1D(channels, 1, padding="same")(y)
    y = layers.ReLU()(y)
    y = layers.BatchNormalization()(y)
    y = SEModule(channels, se_bottleneck)(y)
    return layers.Add()([residual, y])


def build_ecapa_backbone(n_frames, n_mfcc, embedding_dim,
                         channels=256, scale=8, se_bottleneck=128,
                         asp_channels=128, mfa_channels=None):
    """ECAPA-TDNN d-vector backbone.

    Input : (n_frames, n_mfcc) == (80, 13), MFCCs treated as channels.
    Output: (embedding_dim,) speaker embedding.
    """
    if mfa_channels is None:
        mfa_channels = channels * 3            # paper uses 1536 for C=512

    inputs = keras.Input(shape=(n_frames, n_mfcc), name="mfcc_input")

    # Initial frame-level conv
    x = layers.Conv1D(channels, 5, padding="same", name="tdnn_in")(inputs)
    x = layers.ReLU()(x)
    x = layers.BatchNormalization()(x)

    # 3 SE-Res2Blocks with increasing dilation (multi-scale temporal context)
    b1 = _se_res2_block(x,  channels, 3, dilation=2, scale=scale,
                        se_bottleneck=se_bottleneck)
    b2 = _se_res2_block(b1, channels, 3, dilation=3, scale=scale,
                        se_bottleneck=se_bottleneck)
    b3 = _se_res2_block(b2, channels, 3, dilation=4, scale=scale,
                        se_bottleneck=se_bottleneck)

    # Multi-layer Feature Aggregation (concat block outputs) + 1x1 conv
    x = layers.Concatenate(axis=-1)([b1, b2, b3])
    x = layers.Conv1D(mfa_channels, 1, padding="same", name="mfa")(x)
    x = layers.ReLU()(x)

    # Attentive statistics pooling -> utterance vector
    x = AttentiveStatsPooling(asp_channels)(x)
    x = layers.BatchNormalization()(x)

    # Embedding head (kept at cfg.EMBEDDING_DIM so scoring stays identical)
    x = layers.Dense(embedding_dim, name="embedding")(x)
    x = layers.BatchNormalization(name="embedding_bn")(x)

    return keras.Model(inputs, x, name=f"ecapa_tdnn_c{channels}")


# ============================================================================
# Public training functions (interface-identical to sv_models.train_*)
# ============================================================================

def train_ecapa_arcface(X_train, y_train, X_val, y_val, cfg: SVConfig,
                        num_speakers, channels=256,
                        ckpt="/content/drive/MyDrive/thesis_cache/m_ecapa_arcface.keras"):
    """ECAPA-TDNN + ArcFace (AAM-Softmax), the standard ECAPA recipe.
    Reuses sv_models._train_arcface_loop verbatim. Returns (dvector, history).
    """
    backbone = build_ecapa_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM,
                                    channels=channels)
    arc = ArcFaceLayer(num_speakers, scale=cfg.ARCFACE_SCALE,
                       margin=cfg.ARCFACE_MARGIN)
    backbone, history = _train_arcface_loop(backbone, arc, X_train, y_train,
                                            X_val, y_val, cfg, ckpt,
                                            cosine_lr=False)
    return backbone, history


def train_ecapa_softmax(X_train, y_train, X_val, y_val, cfg: SVConfig,
                        num_speakers, channels=256,
                        ckpt="/content/drive/MyDrive/thesis_cache/m_ecapa_softmax.keras"):
    """ECAPA-TDNN + plain Softmax (parity with the softmax baselines).
    Returns (dvector, history) with the classification head stripped.
    """
    backbone = build_ecapa_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM,
                                    channels=channels)
    out = layers.Dense(num_speakers, activation="softmax",
                       name="classification_head")(backbone.output)
    clf = keras.Model(backbone.input, out, name="ecapa_classifier")

    clf.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE,
                                                weight_decay=1e-4),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = clf.fit(X_train, y_train, validation_data=(X_val, y_val),
                epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE,
                callbacks=_fit_callbacks(ckpt), verbose=1)

    dvec = keras.Model(backbone.input,
                       backbone.get_layer("embedding").output,
                       name="dvector_ecapa_softmax")
    return dvec, h.history
