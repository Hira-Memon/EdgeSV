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

import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sv_common import SVConfig, ArcFaceLayer, openset_eer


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
                        cfg: SVConfig, ckpt_path, cosine_lr=False,
                        patience=15, restore_best=True, max_epochs=None,
                        time_budget_min=None, verbose=True,
                        X_os=None, y_os=None, select_on='val_loss',
                        eer_every=1, lr=None, cosine_epochs=None,
                        margin_warmup_epochs=0, recal_bn_X=None):
    """ArcFace training loop: margin applied during training, plain cosine at val.

    MATHS IS UNCHANGED from the original eager implementation — same
    Adam(cfg.LEARNING_RATE, weight_decay=1e-4), same
    SparseCategoricalCrossentropy(from_logits=True), same batching, same
    shuffle seed, same cosine-LR option, same early-stopping criterion.

    WHAT CHANGED (execution only, plus one correctness fix):
      1. The train and val steps run inside @tf.function (graph mode). The
         original dispatched every op through Python individually; ECAPA has
         hundreds of small ops per step, so eager overhead dominated. Pure
         speed change — it does not affect results.
      2. Metrics accumulate on-device via keras.metrics instead of calling
         .numpy() on every batch, which forced a device->host sync per step.
      3. Best weights are kept in RAM and written to disk ONCE at the end,
         instead of a multi-MB .keras write to Google Drive on every improving
         epoch (which, early in training, is nearly every epoch).
      4. CORRECTNESS: restore_best=True reloads the best-val-loss weights into
         the returned model. The original saved the best checkpoint to disk but
         returned the LIVE model, i.e. the final epoch's weights — up to
         `patience` epochs past the best one. Set restore_best=False to
         reproduce the original (last-epoch) behaviour exactly.

      5. OPEN-SET SELECTION: pass X_os / y_os (a speaker-DISJOINT holdout from
         sv_common.split_openset) and select_on='eer' to early-stop and select
         the checkpoint on held-out-speaker EER instead of closed-set val_loss.

         This matters. X_val here contains the SAME speakers as X_train, so
         val_loss measures closed-set classification. A model that memorises
         the training speakers minimises it while producing embeddings that
         generalise poorly to unseen speakers — which is exactly the failure
         mode of a high-capacity model on a small speaker set. select_on='eer'
         selects for the objective you actually care about.

    time_budget_min : stop cleanly after N minutes (Colab session insurance).
    max_epochs      : hard cap independent of cfg.EPOCHS.
    eer_every       : evaluate open-set EER every N epochs (1 = every epoch).

    lr              : override cfg.LEARNING_RATE.
    cosine_epochs   : length of the cosine LR schedule. THIS MATTERS. The
                      original computed the schedule over max_epochs (120),
                      but every ECAPA run early-stopped at 19-22 epochs. At
                      epoch 20 of a 120-epoch cosine, the LR has decayed by
                      ~3% — so the model trained at essentially full LR for its
                      entire life and never got the low-LR consolidation phase
                      where metric-learning embeddings sharpen. Set this near
                      the epoch where you actually expect to stop.
    margin_warmup_epochs : ramp the ArcFace margin linearly from 0 to
                      cfg.ARCFACE_MARGIN over the first N epochs. Standard in
                      ECAPA recipes. Starting at full margin on 200 speakers
                      with ~32 utterances each is aggressive, and the model
                      saturates train accuracy in ~5 epochs before the
                      embedding geometry develops. 0 disables (default).
    recal_bn_X      : if given, re-estimate BatchNorm statistics on this data
                      after restoring best weights (see
                      sv_common.recalibrate_bn).

    Returns (backbone, history) — same contract as before.
    """
    n_epochs = max_epochs or cfg.EPOCHS
    t_start = time.time()

    train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                .shuffle(10000, seed=cfg.SEED).batch(cfg.BATCH_SIZE)
                .prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val))
              .batch(cfg.BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    base_lr = cfg.LEARNING_RATE if lr is None else lr
    sched_len = cosine_epochs or n_epochs
    optimizer = keras.optimizers.Adam(learning_rate=base_lr, weight_decay=1e-4)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    m_loss = keras.metrics.Mean()
    m_acc = keras.metrics.SparseCategoricalAccuracy()
    m_vloss = keras.metrics.Mean()
    m_vacc = keras.metrics.SparseCategoricalAccuracy()

    # Signature with a None batch dim so a short final batch does not retrace.
    x_sig = tf.TensorSpec(shape=(None,) + tuple(X_train.shape[1:]), dtype=tf.float32)
    y_sig = tf.TensorSpec(shape=(None,), dtype=tf.int32)

    @tf.function(input_signature=[x_sig, y_sig])
    def train_step(Xb, yb):
        with tf.GradientTape() as tape:
            emb = backbone(Xb, training=True)
            logits = arcface_layer(emb, labels=yb)      # margin applied
            loss = loss_fn(yb, logits)
        tv = backbone.trainable_variables + arcface_layer.trainable_variables
        optimizer.apply_gradients(zip(tape.gradient(loss, tv), tv))
        m_loss.update_state(loss)
        m_acc.update_state(yb, arcface_layer(emb, labels=None))   # plain cosine

    @tf.function(input_signature=[x_sig, y_sig])
    def val_step(Xb, yb):
        emb = backbone(Xb, training=False)
        logits = arcface_layer(emb, labels=None)        # no margin at val
        m_vloss.update_state(loss_fn(yb, logits))
        m_vacc.update_state(yb, logits)

    y_train = y_train.astype('int32')
    y_val = y_val.astype('int32')

    use_eer = (select_on == 'eer' and X_os is not None and y_os is not None)
    if select_on == 'eer' and not use_eer:
        raise ValueError("select_on='eer' requires X_os and y_os "
                         "(see sv_common.split_openset)")

    best_metric, patience_counter = float('inf'), 0
    best_weights, best_epoch, best_val_loss = None, 0, float('inf')
    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': [],
               'os_eer': []}
    stop_reason = "completed all epochs"
    if use_eer:
        print(f"Selecting on OPEN-SET EER ({len(np.unique(y_os))} disjoint "
              f"speakers, {len(y_os)} utts), not closed-set val_loss.")

    for epoch in range(1, n_epochs + 1):
        for m in (m_loss, m_acc, m_vloss, m_vacc):
            m.reset_state()

        if margin_warmup_epochs and hasattr(arcface_layer, 'set_margin'):
            frac = min(1.0, (epoch - 1) / float(margin_warmup_epochs))
            arcface_layer.set_margin(cfg.ARCFACE_MARGIN * frac)

        for Xb, yb in train_ds:
            train_step(Xb, yb)
        for Xb, yb in val_ds:
            val_step(Xb, yb)

        if cosine_lr:   # schedule length is sched_len, NOT the epoch cap
            new_lr = max(0.5 * base_lr *
                         (1 + np.cos(np.pi * min(epoch, sched_len) / sched_len)), 1e-6)
            optimizer.learning_rate.assign(new_lr)

        e_tr_loss = float(m_loss.result())
        e_va_loss = float(m_vloss.result())
        history['loss'].append(e_tr_loss)
        history['val_loss'].append(e_va_loss)
        history['accuracy'].append(float(m_acc.result()))
        history['val_accuracy'].append(float(m_vacc.result()))

        # --- selection metric -------------------------------------------
        os_eer = np.nan
        if use_eer and (epoch % eer_every == 0):
            os_eer = openset_eer(backbone, X_os, y_os, n=1)
        history['os_eer'].append(os_eer)

        metric = os_eer if use_eer else e_va_loss
        improved = (not np.isnan(metric)) and metric < best_metric

        if verbose:
            eer_str = f" | os_EER {os_eer * 100:5.2f}%" if use_eer and not np.isnan(os_eer) else ""
            print(f"Epoch {epoch:4d}/{n_epochs} — loss {e_tr_loss:.4f} "
                  f"acc {float(m_acc.result()):.3f} | val_loss {e_va_loss:.4f} "
                  f"val_acc {float(m_vacc.result()):.3f}{eer_str}"
                  f"{' *' if improved else ''}")

        if improved:
            best_metric, patience_counter, best_epoch = metric, 0, epoch
            best_val_loss = e_va_loss
            best_weights = [w.numpy() for w in backbone.weights]   # RAM, not Drive
        else:
            patience_counter += 1
            if patience_counter >= patience:
                stop_reason = f"early stopping at epoch {epoch}"
                print(f"Early stopping at epoch {epoch}")
                break

        if time_budget_min is not None and (time.time() - t_start) / 60 >= time_budget_min:
            stop_reason = f"time budget ({time_budget_min} min) reached at epoch {epoch}"
            print(f"Time budget reached at epoch {epoch}; stopping cleanly.")
            break

    if restore_best and best_weights is not None:
        backbone.set_weights(best_weights)
        note = f"restored best weights from epoch {best_epoch}"
        if recal_bn_X is not None:
            from sv_common import recalibrate_bn
            recalibrate_bn(backbone, recal_bn_X)
            if use_eer:
                post = openset_eer(backbone, X_os, y_os, n=1)
                print(f"  open-set EER after BN recalibration: {post * 100:.2f}% "
                      f"(was {best_metric * 100:.2f}%)")
                if post < best_metric:
                    best_metric = post
                else:
                    backbone.set_weights(best_weights)   # revert, it hurt
                    print("  recalibration did not help; reverted")
    else:
        note = "returning LAST-epoch weights (restore_best=False)"

    if ckpt_path:
        backbone.save(ckpt_path)   # written once, not every epoch

    mins = (time.time() - t_start) / 60
    if use_eer:
        print(f"Best open-set EER: {best_metric * 100:.2f}% (epoch {best_epoch}) "
              f"| closed-set val_loss there was {best_val_loss:.4f} | {note}")
    else:
        print(f"Best val_loss: {best_metric:.4f} (epoch {best_epoch}) | {note}")
    print(f"{stop_reason} | {mins:.1f} min | checkpoint: {ckpt_path}")
    return backbone, history


# ============================================================================
# The four public training functions
# ============================================================================

def train_1d_arcface(X_train, y_train, X_val, y_val, cfg: SVConfig, num_speakers,
                     ckpt="/content/drive/MyDrive/THESIS/thesis_cache/m_1d_arcface.keras"):
    """1D CNN + ArcFace. Returns the d-vector backbone (embedding model)."""
    backbone = build_1d_backbone(cfg.N_FRAMES, cfg.N_MFCC, cfg.EMBEDDING_DIM)
    arc = ArcFaceLayer(num_speakers, scale=cfg.ARCFACE_SCALE, margin=cfg.ARCFACE_MARGIN)
    backbone, history = _train_arcface_loop(backbone, arc, X_train, y_train, X_val, y_val,
                                            cfg, ckpt, cosine_lr=True)
    return backbone, history   # backbone IS the d-vector extractor


def train_1d_softmax(X_train, y_train, X_val, y_val, cfg: SVConfig, num_speakers,
                     ckpt="/content/drive/MyDrive/THESIS/thesis_cache/m_1d_softmax.keras"):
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
                     ckpt="/content/drive/MyDrive/THESIS/thesis_cache/m_2d_softmax.keras"):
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
                     ckpt="/content/drive/MyDrive/THESIS/thesis_cache/m_2d_arcface.keras"):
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
