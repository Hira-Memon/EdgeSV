"""
sv_models.py
============================================================================
The four model definitions + training routines, each wrapped into a single
function that returns the trained D-VECTOR (embedding) model, ready for
evaluation via sv_common.load_test_clean_embeddings().

These are faithful extractions of the build + train cells from:
    1D_ArcFace.ipynb               -> train_1d_arcface
    1D_CNN_Classifier.ipynb        -> train_1d_softmax
    tinySV_retrain.ipynb           -> train_2d_softmax
    tinySV_with_ArcFace_retrain.ipynb -> train_2d_arcface

Architectures and hyperparameters are preserved exactly. The only change is
packaging: each function takes the shared (already-normalised) data + an
SVConfig, trains, and returns the embedding model.

NOTE on inputs:
  - 1D models expect X of shape (N, N_FRAMES, N_MFCC)
  - 2D models expect (N, N_FRAMES, N_MFCC, 1); these functions add the channel
    dim internally, so pass the SAME 3D X to all four for consistency.
============================================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sv_common import SVConfig, ArcFaceLayer


# ============================================================================
# Architecture builders
# ============================================================================

def build_1d_backbone(n_frames, n_mfcc, embedding_dim):
    """1D CNN d-vector backbone (outputs the embedding, no head)."""
    inputs = keras.Input(shape=(n_frames, n_mfcc), name="mfcc_input")
    x = layers.Conv1D(32, 3, padding='same', name='conv1')(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.ReLU(name='relu1')(x)
    x = layers.MaxPooling1D(2, name='pool1')(x)

    x = layers.Conv1D(48, 3, padding='same', name='conv2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.ReLU(name='relu2')(x)
    x = layers.MaxPooling1D(2, name='pool2')(x)

    x = layers.Conv1D(64, 3, padding='same', name='conv3')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.ReLU(name='relu3')(x)

    x = layers.GlobalAveragePooling1D(name='gap')(x)
    x = layers.Dropout(0.1)(x)
    x = layers.Dense(embedding_dim, name='embedding')(x)
    return keras.Model(inputs, x, name='tiny_dvector_1d')


def build_2d_backbone(input_shape):
    """TinySV 2D CNN backbone (Table 2 topology) outputting the raw flatten
    embedding (448-dim), no head — matches the ArcFace notebook's backbone."""
    inp = keras.Input(shape=input_shape, name="input")
    x = layers.BatchNormalization()(inp)
    x = layers.GaussianNoise(0.05)(x)
    x = layers.Conv2D(8,  (3, 3), strides=(1, 1), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((3, 3), padding="valid")(x)
    x = layers.Conv2D(16, (3, 3), strides=(1, 1), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2), padding="valid")(x)
    x = layers.Conv2D(32, (3, 3), strides=(1, 1), padding="same", activation="relu")(x)
    x = layers.Conv2D(64, (3, 3), strides=(2, 2), padding="same", activation="relu")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(0.5)(x)
    return keras.Model(inp, x, name="tinysv_backbone_2d")


# ============================================================================
# Shared custom training loop (used by both ArcFace variants)
# ============================================================================

def _train_arcface_loop(backbone, arcface_layer, X_train, y_train, X_val, y_val,
                        cfg: SVConfig, ckpt_path, cosine_lr=False):
    """GradientTape loop with ArcFace margin during training, plain cosine at val.
    Saves best-val-loss backbone to ckpt_path. Returns (backbone, history)."""
    train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                .shuffle(10000, seed=cfg.SEED).batch(cfg.BATCH_SIZE)
                .prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val))
              .batch(cfg.BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    optimizer = keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE, weight_decay=1e-4)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    best_val_loss, patience_counter = float('inf'), 0
    PATIENCE = 15
    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

    for epoch in range(1, cfg.EPOCHS + 1):
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for Xb, yb in train_ds:
            with tf.GradientTape() as tape:
                emb = backbone(Xb, training=True)
                logits = arcface_layer(emb, labels=yb)
                loss = loss_fn(yb, logits)
            tv = backbone.trainable_variables + arcface_layer.trainable_variables
            optimizer.apply_gradients(zip(tape.gradient(loss, tv), tv))
            tr_loss += loss.numpy() * len(yb)
            acc_logits = arcface_layer(emb, labels=None)
            tr_correct += np.sum(np.argmax(acc_logits.numpy(), 1) == yb.numpy())
            tr_total += len(yb)

        va_loss, va_correct, va_total = 0.0, 0, 0
        for Xb, yb in val_ds:
            emb = backbone(Xb, training=False)
            logits = arcface_layer(emb, labels=None)
            va_loss += loss_fn(yb, logits).numpy() * len(yb)
            va_correct += np.sum(np.argmax(logits.numpy(), 1) == yb.numpy())
            va_total += len(yb)

        if cosine_lr:   # 1D-ArcFace notebook applied a cosine LR schedule
            new_lr = max(0.5 * cfg.LEARNING_RATE * (1 + np.cos(np.pi * epoch / cfg.EPOCHS)), 1e-6)
            optimizer.learning_rate.assign(new_lr)

        e_tr_loss, e_va_loss = tr_loss / tr_total, va_loss / va_total
        history['loss'].append(e_tr_loss)
        history['val_loss'].append(e_va_loss)
        history['accuracy'].append(tr_correct / tr_total)
        history['val_accuracy'].append(va_correct / va_total)

        mark = " *" if e_va_loss < best_val_loss else ""
        print(f"Epoch {epoch:4d}/{cfg.EPOCHS} — loss {e_tr_loss:.4f} "
              f"acc {tr_correct/tr_total:.3f} | val_loss {e_va_loss:.4f} "
              f"val_acc {va_correct/va_total:.3f}{mark}")

        if e_va_loss < best_val_loss:
            best_val_loss, patience_counter = e_va_loss, 0
            backbone.save(ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Best val_loss: {best_val_loss:.4f} | checkpoint: {ckpt_path}")
    return backbone, history


# ============================================================================
# The four public training functions
# ============================================================================

def train_1d_arcface(X_train, y_train, X_val, y_val, cfg: SVConfig, num_speakers,
                     ckpt="/content/drive/MyDrive/thesis_cache/m_1d_arcface.keras"):
    """1D CNN + ArcFace. Returns the d-vector backbone (embedding model)."""
    backbone = build_1d_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM)
    arc = ArcFaceLayer(num_speakers, scale=cfg.ARCFACE_SCALE, margin=cfg.ARCFACE_MARGIN)
    backbone, history = _train_arcface_loop(backbone, arc, X_train, y_train, X_val, y_val,
                                            cfg, ckpt, cosine_lr=True)
    return backbone, history   # backbone IS the d-vector extractor


def train_1d_softmax(X_train, y_train, X_val, y_val, cfg: SVConfig, num_speakers,
                     ckpt="/content/drive/MyDrive/thesis_cache/m_1d_softmax.keras"):
    """1D CNN + Softmax. Trains classifier, returns the d-vector model
    (classification head stripped)."""
    inputs = keras.Input(shape=(cfg.N_FRAMES, cfg.N_MFCC), name="mfcc_input")
    backbone = build_1d_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM)
    emb = backbone(inputs)
    out = layers.Dense(num_speakers, activation='softmax', name='classification_head')(emb)
    clf = keras.Model(inputs, out, name='tiny_dvector_1d_softmax')

    clf.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE,
                                                weight_decay=1e-4),
                loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    h = clf.fit(X_train, y_train, validation_data=(X_val, y_val),
                epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE,
                callbacks=_fit_callbacks(ckpt), verbose=1)

    # d-vector model = up to the 'embedding' dense layer
    dvec = keras.Model(backbone.input,
                       backbone.get_layer('embedding').output,
                       name='dvector_1d_softmax')
    return dvec, h.history


def train_2d_softmax(X_train, y_train, X_val, y_val, cfg: SVConfig, num_speakers,
                     ckpt="/content/drive/MyDrive/thesis_cache/m_2d_softmax.keras"):
    """TinySV 2D CNN + Softmax. Returns d-vector model (flatten embedding)."""
    X_train_4d, X_val_4d = X_train[..., np.newaxis], X_val[..., np.newaxis]
    input_shape = (cfg.N_FRAMES, cfg.N_MFCC, 1)

    backbone = build_2d_backbone(input_shape)
    out = layers.Dense(num_speakers, activation="softmax",
                       name="classification_head")(backbone.output)
    clf = keras.Model(backbone.input, out, name="tinysv_classifier_2d")

    clf.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = clf.fit(X_train_4d, y_train, validation_data=(X_val_4d, y_val),
                epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE,
                callbacks=_fit_callbacks(ckpt), verbose=1)

    # d-vector model = the backbone (flatten output), head stripped
    return backbone, h.history


def train_2d_arcface(X_train, y_train, X_val, y_val, cfg: SVConfig, num_speakers,
                     ckpt="/content/drive/MyDrive/thesis_cache/m_2d_arcface.keras"):
    """TinySV 2D CNN + ArcFace. Returns d-vector backbone (flatten embedding)."""
    X_train_4d, X_val_4d = X_train[..., np.newaxis], X_val[..., np.newaxis]
    input_shape = (cfg.N_FRAMES, cfg.N_MFCC, 1)

    backbone = build_2d_backbone(input_shape)
    arc = ArcFaceLayer(num_speakers, scale=cfg.ARCFACE_SCALE, margin=cfg.ARCFACE_MARGIN)
    backbone, history = _train_arcface_loop(backbone, arc, X_train_4d, y_train,
                                            X_val_4d, y_val, cfg, ckpt, cosine_lr=False)
    return backbone, history


# ============================================================================
# Helper
# ============================================================================

def _fit_callbacks(ckpt_path, patience=15):
    return [
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss',
                                        save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                          patience=7, min_lr=1e-6, verbose=1),
    ]
