"""
sv_common.py
============================================================================
Shared utilities for the four Speaker Verification experiment notebooks:
    - 1D_ArcFace
    - 1D_CNN_Classifier   (1D + Softmax)
    - tinySV_retrain      (2D + Softmax)
    - tinySV_with_ArcFace_retrain (2D + ArcFace)

Consolidates the code that was previously copy-pasted across all four:
    * CONFIG constants
    * MFCC extraction
    * dataset loading + caching
    * train/val split + normalisation
    * the ArcFace layer
    * embedding extraction + cosine/best-match scoring
    * EER / AUC / Accuracy / F1 evaluation (full Table 4)
    * inference-time benchmarking (Colab CPU)

USAGE (top of each notebook, after %pip install + drive.mount):
    from sv_common import *
    cfg = SVConfig()                 # defaults match your current notebooks
    # ...or override per experiment, e.g. cfg = SVConfig(EMBEDDING_DIM=64)

Each notebook then only contains: (1) its model-building cell,
(2) its training cell, (3) calls into this module for eval + timing.
============================================================================
"""

import os
import pickle
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import librosa
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, auc as sklearn_auc, accuracy_score, f1_score
)

try:
    from datasets import load_dataset
except Exception:
    load_dataset = None  # only needed when (re)building the cache


# ============================================================================
# 1. CONFIG  — single source of truth for all four notebooks
# ============================================================================

@dataclass
class SVConfig:
    # Feature parameters
    N_MFCC: int = 13
    N_FRAMES: int = 80          # ~1s at 16kHz
    EMBEDDING_DIM: int = 64
    SAMPLE_RATE: int = 16000
    N_FFT: int = 400            # 25ms window
    HOP_LENGTH: int = 160       # 10ms hop
    N_MELS: int = 40

    # Feature type. 'mfcc' (default) reproduces the original pipeline exactly.
    # 'fbank' gives 80-dim log-mel filterbank, which is what ECAPA-TDNN was
    # designed for. Used by the 300-frame / 80-mel ablation.
    FEATURE_TYPE: str = "mfcc"
    N_FBANK: int = 80

    # Dataset parameters
    MAX_SPEAKERS: int = 200
    MAX_UTTS_PER_SPEAKER: int = 50
    MIN_UTTS: int = 10
    dataset_split: str = "train.100"

    # Training parameters
    BATCH_SIZE: int = 64
    EPOCHS: int = 200
    LEARNING_RATE: float = 0.0005

    # ArcFace parameters (ignored by softmax notebooks)
    ARCFACE_SCALE: float = 30.0
    ARCFACE_MARGIN: float = 0.35

    # Reproducibility
    SEED: int = 42

    # Cache location
    CACHE_DIR: str = "/content/drive/MyDrive/THESIS/thesis_cache"

    @property
    def N_FEAT(self) -> int:
        """Feature dimension actually produced (MFCC coefficients or mel bins)."""
        return self.N_FBANK if self.FEATURE_TYPE == "fbank" else self.N_MFCC

    @property
    def cache_file(self) -> str:
        # NOTE: the 'mfcc' key is unchanged from the original so existing
        # caches (and every EdgeSV/TinySV result) remain valid. Only non-mfcc
        # feature types get a distinct suffix.
        base = (f"{self.CACHE_DIR}/librispeech_train100_"
                f"sp{self.MAX_SPEAKERS}_utt{self.MAX_UTTS_PER_SPEAKER}_"
                f"mfcc{self.N_MFCC}_fr{self.N_FRAMES}")
        if self.FEATURE_TYPE != "mfcc":
            base += f"_{self.FEATURE_TYPE}{self.N_FBANK}"
        return base + ".pkl"

    def seed_everything(self):
        random.seed(self.SEED)
        np.random.seed(self.SEED)
        tf.random.set_seed(self.SEED)


# ============================================================================
# 2. MFCC EXTRACTION  (identical to all four notebooks)
# ============================================================================

def extract_mfcc_from_audio(audio_array, sr, target_sr=16000, n_mfcc=13,
                            n_fft=400, hop_length=160, n_mels=40, n_frames=80,
                            random_crop=True):
    """
    Extract fixed-length MFCC features from audio.
    Returns: (n_frames, n_mfcc) numpy array.

    NOTE: random_crop=True matches the TRAINING pipeline (random window).
    For deterministic evaluation you may pass random_crop=False to take a
    centre crop instead — but to reproduce your existing results, leave it True.
    """
    audio = np.array(audio_array, dtype=np.float32)

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    mfccs = librosa.feature.mfcc(
        y=audio, sr=target_sr,
        n_mfcc=n_mfcc, n_fft=n_fft,
        hop_length=hop_length, n_mels=n_mels
    ).T  # -> (time, n_mfcc)

    if mfccs.shape[0] >= n_frames:
        if random_crop:
            start = np.random.randint(0, mfccs.shape[0] - n_frames + 1)
        else:
            start = (mfccs.shape[0] - n_frames) // 2
        mfccs = mfccs[start:start + n_frames]
    else:
        pad_amount = n_frames - mfccs.shape[0]
        mfccs = np.pad(mfccs, ((0, pad_amount), (0, 0)), mode='constant')

    return mfccs


def extract_fbank_from_audio(audio_array, sr, target_sr=16000, n_fbank=80,
                             n_fft=400, hop_length=160, n_frames=300,
                             random_crop=True):
    """80-dim log-mel filterbank — the input ECAPA-TDNN was designed for.

    Same framing as the MFCC path (25 ms window, 10 ms hop) so the only things
    that change are the feature dimension (13 -> 80) and, typically, the crop
    length (80 -> 300 frames, i.e. ~0.8 s -> ~3 s).

    Returns (n_frames, n_fbank) float32.
    """
    if librosa is None:
        raise RuntimeError("librosa not installed.")
    audio = np.asarray(audio_array, dtype=np.float32)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    mel = librosa.feature.melspectrogram(
        y=audio, sr=target_sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_fbank, power=2.0)
    logmel = librosa.power_to_db(mel, ref=np.max)      # (n_fbank, T)
    feat = logmel.T                                     # (T, n_fbank)

    if feat.shape[0] < n_frames:
        pad = n_frames - feat.shape[0]
        feat = np.pad(feat, ((0, pad), (0, 0)), mode='wrap')
    elif feat.shape[0] > n_frames:
        if random_crop:
            start = np.random.randint(0, feat.shape[0] - n_frames + 1)
        else:
            start = (feat.shape[0] - n_frames) // 2
        feat = feat[start:start + n_frames]
    return feat.astype(np.float32)


def extract_features_from_audio(audio_array, sr, cfg: SVConfig,
                                random_crop=True):
    """Dispatch to the MFCC or filterbank front end based on cfg.FEATURE_TYPE.

    cfg.FEATURE_TYPE == 'mfcc' calls extract_mfcc_from_audio with exactly the
    original arguments, so the default path is bit-identical to before.
    """
    if cfg.FEATURE_TYPE == "fbank":
        return extract_fbank_from_audio(
            audio_array, sr, target_sr=cfg.SAMPLE_RATE, n_fbank=cfg.N_FBANK,
            n_fft=cfg.N_FFT, hop_length=cfg.HOP_LENGTH,
            n_frames=cfg.N_FRAMES, random_crop=random_crop)
    return extract_mfcc_from_audio(
        audio_array, sr, target_sr=cfg.SAMPLE_RATE, n_mfcc=cfg.N_MFCC,
        n_fft=cfg.N_FFT, hop_length=cfg.HOP_LENGTH, n_mels=cfg.N_MELS,
        n_frames=cfg.N_FRAMES, random_crop=random_crop)


# ============================================================================
# 3. DATASET LOADING + CACHE
# ============================================================================

def save_cache(data, path):
    with open(path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved cache to {path}")


def load_cache(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded cache from {path}")
    return data


def load_or_build_dataset(cfg: SVConfig):
    """
    Loads the cached training features if present, otherwise streams
    LibriSpeech train.100 from HuggingFace and builds + caches them.

    Returns: (features, labels, speaker_ids)
    """
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)

    if os.path.exists(cfg.cache_file):
        cached = load_cache(cfg.cache_file)
        features, labels = cached['features'], cached['labels']
        speaker_ids = cached['speaker_ids']
        print(f"Loaded from cache: {len(speaker_ids)} speakers, "
              f"{len(features)} utterances")
        return features, labels, speaker_ids

    if load_dataset is None:
        raise RuntimeError("datasets not installed and no cache found.")

    print("Streaming LibriSpeech train.100 from HuggingFace...")
    dataset = load_dataset("openslr/librispeech_asr", "clean",
                           split=cfg.dataset_split, streaming=True)

    speaker_data = defaultdict(list)
    speaker_label_map = {}
    next_label = 0
    total_processed = total_errors = 0

    for sample in dataset:
        speaker_id = str(sample['speaker_id'])

        if speaker_id not in speaker_label_map:
            if len(speaker_label_map) >= cfg.MAX_SPEAKERS:
                if all(len(speaker_data[sid]) >= cfg.MAX_UTTS_PER_SPEAKER
                       for sid in speaker_label_map):
                    break
                continue
            speaker_label_map[speaker_id] = next_label
            next_label += 1

        if len(speaker_data[speaker_id]) >= cfg.MAX_UTTS_PER_SPEAKER:
            continue

        try:
            audio_info = sample['audio']
            # require at least the crop length (plus a little), so the 300-frame
            # ablation is not built mostly from wrap-padded short clips
            min_sec = max(1.0, 0.9 * cfg.N_FRAMES * cfg.HOP_LENGTH / cfg.SAMPLE_RATE)
            if len(audio_info['array']) / audio_info['sampling_rate'] < min_sec:
                continue
            mfccs = extract_features_from_audio(
                audio_info['array'], audio_info['sampling_rate'], cfg)
            speaker_data[speaker_id].append(mfccs)
            total_processed += 1
        except Exception as e:
            total_errors += 1
            if total_errors <= 3:
                print(f"  Error: {e}")
            continue

        if total_processed % 200 == 0:
            n_complete = sum(1 for sid in speaker_data
                             if len(speaker_data[sid]) >= cfg.MAX_UTTS_PER_SPEAKER)
            print(f"  {total_processed} utts | {len(speaker_label_map)} speakers "
                  f"| {n_complete} complete")

    # Build arrays, dropping speakers with too few utterances
    all_features, all_labels, speaker_ids = [], [], []
    for speaker_id, label in sorted(speaker_label_map.items(), key=lambda x: x[1]):
        utts = speaker_data[speaker_id]
        if len(utts) < cfg.MIN_UTTS:
            continue
        speaker_ids.append(speaker_id)
        new_label = len(speaker_ids) - 1
        for mfcc in utts:
            all_features.append(mfcc)
            all_labels.append(new_label)

    features = np.array(all_features, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int32)
    save_cache({'features': features, 'labels': labels,
                'speaker_ids': speaker_ids}, cfg.cache_file)
    print(f"Built dataset: {len(speaker_ids)} speakers, {len(features)} utterances")
    return features, labels, speaker_ids


def split_and_normalize(features, labels, cfg: SVConfig):
    """
    Train/val split + per-coefficient normalisation using TRAIN stats.
    Returns: X_train, X_val, y_train, y_val, mfcc_mean, mfcc_std
    """
    X_train, X_val, y_train, y_val = train_test_split(
        features, labels, test_size=0.2, random_state=cfg.SEED, stratify=labels)

    mfcc_mean = X_train.mean(axis=(0, 1))
    mfcc_std = X_train.std(axis=(0, 1)) + 1e-8

    X_train = (X_train - mfcc_mean) / mfcc_std
    X_val = (X_val - mfcc_mean) / mfcc_std

    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]} | "
          f"post-norm mean {X_train.mean():.4f}, std {X_train.std():.4f}")
    return X_train, X_val, y_train, y_val, mfcc_mean, mfcc_std


def split_openset(features, labels, cfg: SVConfig, n_holdout_speakers=40,
                  verbose=True):
    """SPEAKER-DISJOINT split for open-set model selection.

    WHY THIS EXISTS
    ---------------
    split_and_normalize() uses train_test_split(..., stratify=labels), so the
    SAME speakers appear in train and val. That validation loss measures
    closed-set classification over speakers the model has already seen. It is
    fine as a training diagnostic, but selecting a checkpoint on it selects
    for memorisation, which is the opposite of what speaker verification needs.

    This function instead holds out N speakers ENTIRELY. No utterance from a
    held-out speaker appears in training. EER computed on those speakers is an
    open-set estimate and is the correct quantity to early-stop on.

    Returns:
      X_train, y_train  — closed-set train (labels remapped to 0..K-1)
      X_val,   y_val    — closed-set val, SAME speakers as train (for loss curves)
      X_os,    y_os     — open-set holdout, DISJOINT speakers (for EER selection)
      mfcc_mean, mfcc_std, n_train_speakers

    NOTE: holding out speakers from a fixed 200 reduces the training pool.
    train-clean-100 has 251 speakers, so setting cfg.MAX_SPEAKERS = 251 and
    rebuilding the cache gives you a 51-speaker holdout at NO cost in training
    speakers. That is the preferred route if you can afford one rebuild.
    """
    rng = np.random.RandomState(cfg.SEED)
    all_spk = np.unique(labels)
    if n_holdout_speakers >= len(all_spk):
        raise ValueError(f"n_holdout_speakers={n_holdout_speakers} >= "
                         f"{len(all_spk)} available speakers")

    holdout_spk = rng.choice(all_spk, size=n_holdout_speakers, replace=False)
    is_os = np.isin(labels, holdout_spk)

    X_os_raw, y_os = features[is_os], labels[is_os]
    X_tr_raw, y_tr = features[~is_os], labels[~is_os]

    # remap remaining speaker labels to a contiguous 0..K-1 range
    remaining = np.unique(y_tr)
    remap = {old: new for new, old in enumerate(remaining)}
    y_tr = np.array([remap[v] for v in y_tr], dtype=np.int32)

    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_raw, y_tr, test_size=0.2, random_state=cfg.SEED, stratify=y_tr)

    # normalisation stats come from TRAIN only, exactly as split_and_normalize
    mfcc_mean = X_train.mean(axis=(0, 1))
    mfcc_std = X_train.std(axis=(0, 1)) + 1e-8

    X_train = (X_train - mfcc_mean) / mfcc_std
    X_val = (X_val - mfcc_mean) / mfcc_std
    X_os = (X_os_raw - mfcc_mean) / mfcc_std

    if verbose:
        print(f"Open-set split (seed {cfg.SEED}):")
        print(f"  train {X_train.shape[0]} utts / {len(remaining)} speakers")
        print(f"  val   {X_val.shape[0]} utts / same {len(remaining)} speakers "
              f"(closed-set, for loss curves only)")
        print(f"  holdout {X_os.shape[0]} utts / {n_holdout_speakers} speakers "
              f"(DISJOINT — for EER-based selection)")
    return (X_train, y_train, X_val, y_val, X_os, y_os.astype(np.int32),
            mfcc_mean, mfcc_std, len(remaining))


def openset_eer(model, X_os, y_os, n=1, batch_size=256, max_speakers=None):
    """Mean per-speaker EER on the speaker-disjoint holdout.

    Uses the SAME trial construction as evaluate_full_table4 (via
    _per_speaker_trials), so the number is directly comparable to the Table 4
    EER — just computed on held-out train speakers instead of test-clean.

    Cheap enough to call every epoch: one forward pass plus numpy scoring.
    """
    needs_channel = False
    try:
        needs_channel = (len(model.input_shape) == 4)
    except Exception:
        pass
    X_in = X_os[..., np.newaxis] if needs_channel else X_os

    emb = model.predict(X_in, batch_size=batch_size, verbose=0)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

    speakers = np.unique(y_os)
    if max_speakers is not None and len(speakers) > max_speakers:
        speakers = speakers[:max_speakers]

    eers = []
    for spk in speakers:
        trial = _per_speaker_trials(emb, y_os, spk, n)
        if trial is None:
            continue
        scores, lab = trial
        if lab.sum() == 0 or lab.sum() == len(lab):
            continue
        fpr, tpr, _ = roc_curve(lab, scores)
        fnr = 1 - tpr
        i = np.nanargmin(np.abs(fnr - fpr))
        eers.append(float(np.mean([fpr[i], fnr[i]])))
    return float(np.mean(eers)) if eers else np.nan


def recalibrate_bn(model, X, n_batches=200, batch_size=64, momentum=None,
                   seed=0, verbose=True):
    """Re-estimate BatchNorm moving statistics from data, properly.

    A naive re-estimation loop is misleading: Keras BatchNormalization defaults
    to momentum=0.99, so N forward passes only move the moving averages
    1 - 0.99**N of the way. Thirty batches gets you ~26%, which looks like
    "recalibration did not help" when it simply did not happen.

    This temporarily lowers momentum (default 0.0 = replace outright with a
    running average over the passes), runs n_batches in training mode so only
    the BN statistics update, then restores the original momentum.

    Relevant here because ECAPA's best open-set checkpoint lands around epoch
    5-7, when the network is still changing fast and the moving averages lag
    badly behind the batch statistics.
    """
    bns = [l for l in model.layers
           if isinstance(l, keras.layers.BatchNormalization)]
    # nested custom layers (Res2NetConv1D) hold their own BNs
    for l in model.layers:
        for sub in getattr(l, 'bns', []):
            if isinstance(sub, keras.layers.BatchNormalization):
                bns.append(sub)
    if not bns:
        return model

    original = [b.momentum for b in bns]
    target_m = 0.9 if momentum is None else momentum
    for b in bns:
        b.momentum = target_m

    rng = np.random.RandomState(seed)
    needs_channel = False
    try:
        needs_channel = (len(model.input_shape) == 4)
    except Exception:
        pass

    for _ in range(n_batches):
        idx = rng.choice(len(X), min(batch_size, len(X)), replace=False)
        xb = X[idx][..., np.newaxis] if needs_channel else X[idx]
        model(xb, training=True)

    for b, m in zip(bns, original):
        b.momentum = m
    if verbose:
        print(f"  recalibrated {len(bns)} BN layers over {n_batches} batches "
              f"(momentum {target_m} during pass)")
    return model


# ============================================================================
# 4. ARCFACE LAYER  (used by the two ArcFace notebooks)
# ============================================================================

class ArcFaceLayer(keras.layers.Layer):
    """Additive Angular Margin (ArcFace) head.

    Call with labels during TRAINING (applies the angular margin),
    or with labels=None for plain cosine logits (use for honest accuracy
    reporting and at inference time).
    """
    def __init__(self, n_classes, scale=30.0, margin=0.35, **kwargs):
        super().__init__(**kwargs)
        self.n_classes = n_classes
        self.scale = scale
        self.margin = margin
        # Live margin, assignable during training for warm-up. Initialised to
        # `margin`, so if nothing ever assigns it the behaviour is identical to
        # the original fixed-margin layer.
        self._margin_var = tf.Variable(margin, trainable=False,
                                       dtype=tf.float32, name="arcface_margin")

    def set_margin(self, value):
        """Assign the live margin (used for warm-up schedules)."""
        self._margin_var.assign(float(value))

    def build(self, input_shape):
        self.W = self.add_weight(
            name="arcface_W", shape=(input_shape[-1], self.n_classes),
            initializer="glorot_uniform", trainable=True)

    def call(self, embeddings, labels=None):
        x = tf.nn.l2_normalize(embeddings, axis=1)
        W = tf.nn.l2_normalize(self.W, axis=0)
        cos = tf.matmul(x, W)                       # cosine logits
        if labels is None:
            return self.scale * cos
        theta = tf.acos(tf.clip_by_value(cos, -1.0 + 1e-7, 1.0 - 1e-7))
        target = tf.cos(theta + self._margin_var)
        onehot = tf.one_hot(tf.cast(labels, tf.int32), depth=self.n_classes)
        logits = tf.where(tf.cast(onehot, tf.bool), target, cos)
        return self.scale * logits

    def get_config(self):
        cfg = super().get_config()
        cfg.update(dict(n_classes=self.n_classes,
                        scale=self.scale, margin=self.margin))
        return cfg


# ============================================================================
# 5. EMBEDDING EXTRACTION + SCORING
# ============================================================================

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def best_match_score(test_emb, enrolled_embs):
    """TinySV ASV: max cosine similarity vs all enrolled vectors."""
    return max(cosine_sim(test_emb, e) for e in enrolled_embs)


def load_test_clean_features(mfcc_mean, mfcc_std, cfg: SVConfig,
                             random_crop=False, use_cache=True):
    """
    Streams LibriSpeech test-clean (unseen speakers), extracts MFCCs and
    normalises with TRAIN stats. Returns the FEATURES only.

    ADDED (v2): this is the model-independent half of
    load_test_clean_embeddings, split out and cached to disk. The streaming
    download + librosa pass over test-clean used to be repeated once per
    model; with five architectures (and three widths in the ECAPA sweep)
    that is eight redundant passes. Cached features make every evaluation
    after the first a pure forward pass.

    The cache key includes the MFCC parameters AND the normalisation stats,
    so a different training split can never silently reuse stale features.
    Numbers are unchanged: same extraction, same order, same normalisation.

    Returns: X_test (N, F, M), y_test (N,), n_speakers
    """
    cache_path = None
    if use_cache:
        stat_key = float(np.sum(mfcc_mean) + np.sum(mfcc_std))
        ftag = ("" if cfg.FEATURE_TYPE == "mfcc"
                else f"_{cfg.FEATURE_TYPE}{cfg.N_FBANK}")
        cache_path = (f"{cfg.CACHE_DIR}/testclean_mfcc{cfg.N_MFCC}_"
                      f"fr{cfg.N_FRAMES}_rc{int(random_crop)}{ftag}_"
                      f"{stat_key:.6f}.npz")
        if os.path.exists(cache_path):
            z = np.load(cache_path)
            X_test, y_test = z['X'], z['y']
            n_spk = int(z['n_speakers'])
            print(f"Test features from cache: {len(X_test)} utterances "
                  f"from {n_spk} speakers  ({cache_path})")
            return X_test, y_test, n_spk

    if load_dataset is None:
        raise RuntimeError("datasets not installed.")

    print("Loading LibriSpeech test-clean (unseen speakers)...")
    test_dataset = load_dataset("openslr/librispeech_asr", "clean",
                                split="test", streaming=True)

    test_speaker_data = defaultdict(list)
    for sample in test_dataset:
        sid = str(sample['speaker_id'])
        try:
            audio_array = sample['audio']['array']
            sr = sample['audio']['sampling_rate']
            if len(audio_array) / sr < 1.0:
                continue
            mfccs = extract_features_from_audio(
                audio_array, sr, cfg, random_crop=random_crop)
            mfccs = (mfccs - mfcc_mean) / mfcc_std
            test_speaker_data[sid].append(mfccs)
        except Exception:
            continue

    speaker_ids = list(test_speaker_data.keys())
    X_test, y_test = [], []
    for i, sid in enumerate(speaker_ids):
        for mfcc in test_speaker_data[sid]:
            X_test.append(mfcc)
            y_test.append(i)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)
    print(f"Test set: {len(X_test)} utterances from {len(speaker_ids)} speakers")

    if cache_path:
        try:
            os.makedirs(cfg.CACHE_DIR, exist_ok=True)
            np.savez_compressed(cache_path, X=X_test, y=y_test,
                                n_speakers=len(speaker_ids))
            print(f"  cached -> {cache_path}")
        except Exception as e:
            print(f"  (could not cache test features: {e})")

    return X_test, y_test, len(speaker_ids)


def load_test_clean_embeddings(dvector_model, mfcc_mean, mfcc_std, cfg: SVConfig,
                               random_crop=False, use_cache=True):
    """
    Streams LibriSpeech test-clean (unseen speakers), extracts MFCCs,
    normalises with TRAIN stats, and returns L2-normalised embeddings.

    Behaviour is unchanged; feature extraction is now delegated to
    load_test_clean_features(), which caches (see its docstring).

    Returns: emb_test (N, D), y_test (N,), n_speakers
    """
    X_test, y_test, n_speakers = load_test_clean_features(
        mfcc_mean, mfcc_std, cfg, random_crop=random_crop, use_cache=use_cache)

    # 2D models expect a trailing channel dim (N, F, M, 1); 1D models don't.
    # ECAPA takes rank-3 input like the 1D models, so this needs no change.
    try:
        needs_channel = (len(dvector_model.input_shape) == 4)
    except Exception:
        needs_channel = False
    X_in = X_test[..., np.newaxis] if needs_channel else X_test

    emb = dvector_model.predict(X_in, batch_size=128, verbose=1)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    return emb, y_test, n_speakers


# ============================================================================
# 6. FULL TABLE 4 EVALUATION  (Accuracy, F1, EER, AUC)
# ============================================================================

def _per_speaker_trials(emb_test, y_test, spk, n, balance=True,
                        impostor_ratio=1, seed=42):
    """Build (scores, labels) for one enrolled speaker with n enrollment utts.

    Returns None if the speaker has <= n utterances (can't enroll + query).

    balance=True (default) samples a balanced impostor set: `impostor_ratio`
    impostor (negative) trials per genuine (positive) trial. This matches the
    standard SV evaluation protocol used by the TinySV paper. Without it, the
    ~1:40 genuine:impostor ratio on test-clean makes F1/precision meaningless
    (EER and AUC are rate-based and unaffected either way).

    balance=False reproduces the old all-impostors behaviour.
    """
    spk_idx = np.where(y_test == spk)[0]
    if len(spk_idx) <= n:
        return None

    enrolled = emb_test[spk_idx[:n]]
    enrolled_set = set(spk_idx[:n].tolist())

    pos_idx = [i for i in spk_idx if i not in enrolled_set]          # genuine
    neg_idx = [i for i in range(len(y_test)) if y_test[i] != spk]    # impostor

    if balance:
        rng = np.random.default_rng(seed + int(spk))
        n_neg = min(len(neg_idx), impostor_ratio * len(pos_idx))
        neg_idx = rng.choice(neg_idx, size=n_neg, replace=False).tolist()

    query_idx = pos_idx + neg_idx
    scores = np.array([best_match_score(emb_test[i], enrolled) for i in query_idx])
    labels = np.array([1 if y_test[i] == spk else 0 for i in query_idx])
    return scores, labels


def find_global_tau_on_val(emb_val, y_val, n):
    """
    Compute a single global threshold tau at the EER operating point on the
    VALIDATION set, using the SAME n-enrollment best-match protocol used on test.

    Validation here = the held-out 20% split of the TRAINING speakers (seen
    speakers). Trials are pooled across all validation speakers that can supply
    more than n utterances, then the EER threshold of the pooled ROC is returned.

    This is the paper-faithful "set tau on validation, apply to test" recipe,
    adapted to the unseen-speaker test protocol (a single global tau rather than
    a per-speaker one, since validation and test speakers do not correspond).

    Returns: float tau, or None if no validation speaker has > n utterances
    (e.g. n=16 is typically unsupported, as val has ~10 utts/speaker).
    """
    speakers = np.unique(y_val)
    all_scores, all_labels = [], []
    for spk in speakers:
        trial = _per_speaker_trials(emb_val, y_val, spk, n)
        if trial is None:
            continue
        scores, labels = trial
        all_scores.append(scores)
        all_labels.append(labels)

    if not all_scores:
        return None
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return None

    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    return float(thr[eer_idx])


def evaluate_full_table4(emb_test, y_test, n_values=(1, 8, 16), label="",
                         threshold_mode="eer_on_test",
                         emb_val=None, y_val=None):
    """
    Computes Accuracy, F1, EER, AUC averaged over enrolled speakers, for each
    n in n_values — matching the structure of TinySV's Table 4.

    EER and AUC are threshold-FREE and are therefore IDENTICAL regardless of
    threshold_mode. Only Accuracy and F1 depend on the threshold tau:

    threshold_mode:
      "eer_on_test" : tau = per-speaker EER threshold on the test trials
                      (EER operating point; needs no extra data). Default.
      "global_tau"  : tau = single global EER threshold computed on the
                      VALIDATION set for that n, then applied to test
                      (paper-faithful). Requires emb_val and y_val. If the
                      validation set cannot support a given n (too few utts
                      per speaker), that n FALLS BACK to "eer_on_test" with a
                      printed warning, so the table is never silently wrong.

    Returns a pandas DataFrame, one row per n. In "global_tau" mode the table
    also carries 'tau' and 'tau_source' columns for transparency.
    """
    if threshold_mode == "global_tau" and (emb_val is None or y_val is None):
        raise ValueError("threshold_mode='global_tau' requires emb_val and y_val.")

    speakers = np.unique(y_test)
    rows = []
    for n in n_values:
        # --- decide the threshold strategy for this n ---
        tau_global, tau_source = None, "eer_on_test"
        if threshold_mode == "global_tau":
            tau_global = find_global_tau_on_val(emb_val, y_val, n)
            if tau_global is None:
                print(f"  [warn] n={n}: validation set cannot support {n} "
                      f"enrollment utts; falling back to EER-on-test for Acc/F1.")
                tau_source = "eer_on_test (fallback)"
            else:
                tau_source = "global_tau (val)"

        acc_l, f1_l, eer_l, auc_l, used = [], [], [], [], 0
        for spk in speakers:
            trial = _per_speaker_trials(emb_test, y_test, spk, n)
            if trial is None:
                continue
            scores, labels = trial
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue  # need both classes present

            # EER + AUC are threshold-free (same in both modes)
            fpr, tpr, thr = roc_curve(labels, scores)
            fnr = 1 - tpr
            eer_idx = np.nanargmin(np.abs(fnr - fpr))
            eer = float(np.mean([fpr[eer_idx], fnr[eer_idx]]))
            roc_auc = float(sklearn_auc(fpr, tpr))

            # Accuracy + F1 use either the global val-tau or the test EER-tau
            tau = tau_global if tau_global is not None else thr[eer_idx]
            preds = (scores > tau).astype(int)

            acc_l.append(accuracy_score(labels, preds))
            f1_l.append(f1_score(labels, preds, zero_division=0))
            eer_l.append(eer)
            auc_l.append(roc_auc)
            used += 1

        row = dict(n=n, accuracy=np.mean(acc_l), f1=np.mean(f1_l),
                   eer=np.mean(eer_l), auc=np.mean(auc_l), n_speakers=used) \
              if used > 0 else \
              dict(n=n, accuracy=np.nan, f1=np.nan, eer=np.nan, auc=np.nan,
                   n_speakers=0)
        if used == 0:
            print(f"  [warn] n={n}: no test speaker has more than {n} "
                  f"utterances — row reported as N/A (like n=64 on test-clean).")
        if threshold_mode == "global_tau":
            row["tau"] = tau_global if tau_global is not None else np.nan
            row["tau_source"] = tau_source
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\n{'='*70}\nTable 4 — {label}  [threshold: {threshold_mode}]\n{'='*70}")
    fmt = {'accuracy': '{:.3f}'.format, 'f1': '{:.3f}'.format,
           'eer': '{:.1%}'.format, 'auc': '{:.3f}'.format}
    if 'tau' in df.columns:
        fmt['tau'] = '{:.4f}'.format
    print(df.to_string(index=False, formatters=fmt))
    return df


def combine_table4(named_dfs: Dict[str, pd.DataFrame]):
    """Stack multiple model DataFrames into one tidy comparison table.
    named_dfs: {"1D + ArcFace": df1, "TinySV + Softmax": df2, ...}
    """
    out = []
    for name, df in named_dfs.items():
        d = df.copy()
        d.insert(0, "model", name)
        out.append(d)
    combined = pd.concat(out, ignore_index=True)
    return combined.sort_values(["n", "model"]).reset_index(drop=True)


# ============================================================================
# 7. INFERENCE-TIME BENCHMARK  (Colab CPU)
# ============================================================================

def benchmark_inference_cpu(model, input_shape, n_warmup=10, n_runs=200,
                            force_cpu=True, label=""):
    """
    Measures average single-sample inference time for `model` on CPU.
    input_shape: shape of ONE sample WITHOUT batch dim, e.g. (80, 13)
                 for 1D models or (80, 13, 1) for 2D models.

    Returns dict with mean_ms, std_ms, p50_ms, p95_ms.
    """
    device = '/CPU:0' if force_cpu else None
    x = np.random.randn(1, *input_shape).astype(np.float32)

    def _predict():
        return model(x, training=False)

    ctx = tf.device(device) if device else _nullcontext()
    with ctx:
        for _ in range(n_warmup):      # warm up (graph build, caches)
            _predict()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _predict()
            times.append((time.perf_counter() - t0) * 1000.0)  # ms

    times = np.array(times)
    res = dict(label=label, mean_ms=float(times.mean()),
               std_ms=float(times.std()), p50_ms=float(np.percentile(times, 50)),
               p95_ms=float(np.percentile(times, 95)), n_runs=n_runs)
    print(f"[{label}] mean {res['mean_ms']:.3f} ms  "
          f"(std {res['std_ms']:.3f}, p50 {res['p50_ms']:.3f}, "
          f"p95 {res['p95_ms']:.3f}) over {n_runs} runs")
    return res


class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *a): return False


# ----------------------------------------------------------------------------
# Robust variants used by the standalone inference-timing notebook
# ----------------------------------------------------------------------------

def benchmark_keras_cpu(model, input_shape, n_warmup=10, n_runs=1000, label="",
                        input_seed=0):
    """
    Time a Keras model's single-sample inference on CPU — works even inside a
    GPU runtime by CLONING the weights into a CPU-resident copy of the model.

    input_seed: fixes the random seed used to generate the dummy input, so the
    SAME input tensor is applied when comparing multiple models (per supervisor
    request). Pass the same input_seed to every call in a comparison run.
    """
    rng = np.random.default_rng(input_seed)
    x_np = rng.standard_normal((1, *input_shape)).astype(np.float32)
    with tf.device('/CPU:0'):
        cpu_model = keras.models.clone_model(model)
        cpu_model.set_weights(model.get_weights())
        x = tf.constant(x_np)
        for _ in range(n_warmup):
            _ = cpu_model(x, training=False)
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = cpu_model(x, training=False)
            ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.array(ts)
    res = dict(label=label, backend="keras-cpu", mean_ms=float(ts.mean()),
               std_ms=float(ts.std()), p50_ms=float(np.percentile(ts, 50)),
               p95_ms=float(np.percentile(ts, 95)), n_runs=n_runs,
               input_seed=input_seed)
    print(f"[keras-cpu] {label:18s} mean {res['mean_ms']:.3f} ms  "
          f"(std {res['std_ms']:.3f}, p50 {res['p50_ms']:.3f}, "
          f"p95 {res['p95_ms']:.3f})  [n={n_runs}, seed={input_seed}]")
    return res


def convert_to_tflite_dynamic(model, out_path):
    """
    Convert a Keras model to a dynamic-range-quantized TFLite model:
    INT8 weights, float activations, float32 I/O. This matches the 'hybrid'
    quantization used for the on-device deployment, and needs no representative
    dataset. Saves to out_path, returns the model bytes.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl = converter.convert()
    with open(out_path, 'wb') as f:
        f.write(tfl)
    print(f"  TFLite saved: {out_path}  ({len(tfl)/1024:.1f} KB)")
    return tfl


def benchmark_tflite(tflite_path, n_warmup=10, n_runs=1000, label="",
                     input_seed=0):
    """
    Time a TFLite model's single-sample inference via the interpreter (CPU).
    INT8 is what actually runs on the microcontroller, so this is the closest
    Colab proxy to on-device latency. Input shape is read from the model.

    input_seed: same contract as benchmark_keras_cpu — fixes the dummy input so
    the same tensor is used when comparing models head-to-head.
    """
    rng = np.random.default_rng(input_seed)
    interp = tf.lite.Interpreter(model_path=tflite_path)
    inp = interp.get_input_details()[0]
    shape = list(inp['shape']); shape[0] = 1
    interp.resize_tensor_input(inp['index'], shape)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    x = rng.standard_normal(inp['shape']).astype(np.float32)
    if inp['dtype'] != np.float32:        # full-int8 case (not used by dynamic PTQ)
        x = x.astype(inp['dtype'])

    for _ in range(n_warmup):
        interp.set_tensor(inp['index'], x); interp.invoke()
    ts = []
    for _ in range(n_runs):
        interp.set_tensor(inp['index'], x)
        t0 = time.perf_counter(); interp.invoke()
        ts.append((time.perf_counter() - t0) * 1000.0)
        _ = interp.get_tensor(out['index'])
    ts = np.array(ts)
    res = dict(label=label, backend="tflite-cpu", mean_ms=float(ts.mean()),
               std_ms=float(ts.std()), p50_ms=float(np.percentile(ts, 50)),
               p95_ms=float(np.percentile(ts, 95)), n_runs=n_runs,
               input_seed=input_seed)
    print(f"[tflite   ] {label:18s} mean {res['mean_ms']:.3f} ms  "
          f"(std {res['std_ms']:.3f}, p50 {res['p50_ms']:.3f}, "
          f"p95 {res['p95_ms']:.3f})  [n={n_runs}, seed={input_seed}]")
    return res


# ============================================================================
# MULTI-SEED REPEAT  (mean +/- std for robust claims)
# ============================================================================

def run_multiseed(train_fn, X_train, y_train, X_val, y_val, mfcc_mean, mfcc_std,
                  cfg, num_speakers, seeds=(42, 1, 7), n_values=(1, 8, 16),
                  label="", threshold_mode="eer_on_test", emb_val_fn=None):
    """
    Train the SAME model once per seed and aggregate the Table-4 metrics as
    mean +/- std across seeds, so claims rest on more than a single run.

    train_fn  : one of the sv_models.train_* functions
    seeds     : iterable of integer seeds (one full retrain each)
    Returns   : (summary_df  -> per-n mean & std for accuracy/f1/eer/auc,
                 raw_df      -> every (seed, n) row)
    """
    per_run = []
    for s in seeds:
        print(f"\n########## {label} | seed={s} ##########")
        cfg.SEED = s
        cfg.seed_everything()

        model = train_fn(X_train, y_train, X_val, y_val, cfg, num_speakers)
        if isinstance(model, tuple):      # train_* now return (model, history)
            model = model[0]
        emb_test, y_test, _ = load_test_clean_embeddings(
            model, mfcc_mean, mfcc_std, cfg)

        kwargs = dict(n_values=n_values, label=f"{label} (seed {s})",
                      threshold_mode=threshold_mode)
        if threshold_mode == "global_tau":
            if emb_val_fn is None:
                raise ValueError("global_tau mode needs emb_val_fn to make val embeddings.")
            kwargs["emb_val"] = emb_val_fn(model, X_val)
            kwargs["y_val"] = y_val

        df = evaluate_full_table4(emb_test, y_test, **kwargs)
        df["seed"] = s
        per_run.append(df)

    raw_df = pd.concat(per_run, ignore_index=True)
    metrics = ["accuracy", "f1", "eer", "auc"]
    agg = raw_df.groupby("n")[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    summary_df = agg.reset_index()
    summary_df.insert(0, "model", label)

    print(f"\n{'='*72}\n{label} — mean +/- std over seeds {tuple(seeds)}\n{'='*72}")
    for _, r in summary_df.iterrows():
        print(f"  n={int(r['n']):>2}  "
              f"EER {r['eer_mean']:.1%} +/- {r['eer_std']:.1%}   "
              f"AUC {r['auc_mean']:.3f} +/- {r['auc_std']:.3f}   "
              f"Acc {r['accuracy_mean']:.3f} +/- {r['accuracy_std']:.3f}   "
              f"F1 {r['f1_mean']:.3f} +/- {r['f1_std']:.3f}")
    return summary_df, raw_df


def combine_multiseed(named_summaries):
    """Stack multiple run_multiseed summary_dfs into one comparison table."""
    return (pd.concat(named_summaries.values(), ignore_index=True)
            .sort_values(["n", "model"]).reset_index(drop=True))


# ============================================================================
# LOSS-CURVE PLOTTING  (train vs val, all four models)
# ============================================================================

def plot_loss_curves(histories, save_path=None, ncols=2):
    """
    Plot training vs validation loss for one or more models.

    histories: dict {model_label: history} where history is either a Keras
               History.history dict or the dict returned by _train_arcface_loop
               (both expose 'loss' and 'val_loss').

    save_path: if given, saves the figure (e.g. '.../loss_curves.png', dpi=150).
    """
    import matplotlib.pyplot as plt
    n = len(histories)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows),
                             squeeze=False)
    axes = axes.flatten()

    for ax, (label, h) in zip(axes, histories.items()):
        ax.plot(h['loss'], label='train')
        ax.plot(h['val_loss'], label='validation')
        best = int(np.argmin(h['val_loss']))
        ax.axvline(best, ls='--', c='grey', lw=1,
                   label=f'best val (epoch {best+1})')
        ax.set_title(label)
        ax.set_xlabel('epoch'); ax.set_ylabel('loss')
        ax.legend(); ax.grid(alpha=0.3)

    for ax in axes[n:]:        # hide any unused panels
        ax.axis('off')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"saved {save_path}")
    return fig
