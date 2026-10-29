"""
sv_frontend_sweep.py
============================================================================
Empirical justification for the 80 x 13 MFCC front end.

THE QUESTION
------------
The thesis fixes N_FRAMES = 80 and N_MFCC = 13 without argument, and then
lists "compatibility with the front-end" as a design constraint on the
extractor (Sec. 4.3). That is circular: the model is justified by the front
end and the front end is justified by nothing. A reviewer will ask, and a
committee member already did.

This module answers it by measurement instead of assertion: train the
proposed 1D-CNN + ArcFace extractor across a grid of (frames, coefficients)
and show where 80 x 13 sits on the accuracy-vs-memory curve.

WHY IT IS CHEAP
---------------
librosa.feature.mfcc computes DCT-II of the log-mel spectrogram and keeps the
first n_mfcc rows. Computing 40 coefficients and truncating to 13 is
therefore EXACTLY what n_mfcc=13 produces, not an approximation. Frames are a
sub-window of a longer extraction. So ONE master cache at
(300 frames x 40 coefficients) yields every smaller configuration by slicing:

    one ~20 min cache build, then ~4 min per configuration.

THE CONTROL THAT MATTERS
------------------------
Also run compare_on_rich_input(): train the SAME compact extractor on the
300 x 80 filterbank input the ECAPA ablation uses. This is the control for
the paper's central claim.

  - If EdgeSV also improves several-fold on rich input, the story is "every
    model benefits from more context" and the ECAPA result says nothing
    special.
  - If EdgeSV gains little while ECAPA gains ~5x, the claim is strong and
    specific: the compact model already extracts nearly all the speaker
    information present in the small representation, while the
    high-capacity model cannot compensate for missing temporal context.

That single run costs ~5 minutes and reuses the fbank cache already built for
the ECAPA ablation. It is the highest-value experiment remaining.

A NOTE ON COMPARABILITY
-----------------------
The master cache uses the duration gate implied by 300 frames (~2.7 s), so
short utterances that the published 80-frame runs included are excluded here.
Every point in the sweep therefore sees the SAME utterances, which is what
makes the internal comparison valid, but the sweep's own 80 x 13 point may
differ slightly from Table 5.2. Quote the sweep's 80 x 13 as the reference
WITHIN the sweep; do not mix it with Table 5.2 numbers.
============================================================================
"""

import copy
import time

import numpy as np
import pandas as pd

from sv_common import (SVConfig, load_or_build_dataset, split_openset,
                       load_test_clean_embeddings, evaluate_full_table4)
from sv_models import train_1d_arcface


# ============================================================================
# Master cache + slicing
# ============================================================================

def make_master_config(base_cfg: SVConfig, frames=300, n_mfcc=40,
                       max_speakers=251):
    """Config for the ONE cache every sweep point is sliced from.

    n_mfcc=40 is the ceiling here because N_MELS=40: the DCT cannot produce
    more coefficients than there are mel bands. Raise N_MELS if you want a
    grid beyond 40 coefficients.
    """
    cfg = copy.deepcopy(base_cfg)
    cfg.FEATURE_TYPE = "mfcc"
    cfg.N_FRAMES = frames
    cfg.N_MFCC = n_mfcc
    cfg.MAX_SPEAKERS = max_speakers
    if n_mfcc > cfg.N_MELS:
        raise ValueError(f"n_mfcc={n_mfcc} > N_MELS={cfg.N_MELS}; "
                         f"the DCT cannot produce more coefficients than "
                         f"mel bands. Raise cfg.N_MELS.")
    return cfg


def slice_features(X_master, n_frames, n_mfcc, frame_mode="center"):
    """Derive a (n_frames, n_mfcc) view from the (300, 40) master features.

    Coefficient slicing is EXACT (DCT truncation). Frame slicing takes a
    centre window by default so the result is deterministic; 'head' takes the
    leading window.
    """
    T = X_master.shape[1]
    if n_frames > T or n_mfcc > X_master.shape[2]:
        raise ValueError(f"cannot slice ({n_frames},{n_mfcc}) out of "
                         f"({T},{X_master.shape[2]})")
    if frame_mode == "center":
        start = (T - n_frames) // 2
    else:
        start = 0
    return X_master[:, start:start + n_frames, :n_mfcc]


def input_bytes(n_frames, n_mfcc, dtype_bytes=4):
    return n_frames * n_mfcc * dtype_bytes


# ============================================================================
# The sweep
# ============================================================================

def sweep_frontend(cfg_master: SVConfig, features_master, labels_master,
                   frame_list=(40, 80, 160, 300),
                   mfcc_list=(13, 20, 40),
                   n_holdout=51, n_values=(1, 8, 16),
                   epochs=200, patience=15,
                   ckpt_dir="/content/drive/MyDrive/thesis_cache",
                   verbose=True):
    """Train the 1D-CNN + ArcFace extractor at each (frames, coefficients).

    Uses the SAME train_1d_arcface as the published model, so the only thing
    varying across rows is the front end. Selection is on speaker-disjoint
    open-set EER, consistently across all points.

    Returns a tidy DataFrame: frames, n_mfcc, params, input_bytes, eer_n1, ...
    """
    rows = []
    for n_frames in frame_list:
        for n_mfcc in mfcc_list:
            tag = f"{n_frames}x{n_mfcc}"
            if verbose:
                print(f"\n{'=' * 68}\nfront end {tag}\n{'=' * 68}")
            try:
                t0 = time.time()
                cfg = copy.deepcopy(cfg_master)
                cfg.N_FRAMES, cfg.N_MFCC = n_frames, n_mfcc

                X = slice_features(features_master, n_frames, n_mfcc)
                (X_tr, y_tr, X_v, y_v, X_os, y_os,
                 mu, sd, n_spk) = split_openset(X, labels_master, cfg,
                                                n_holdout_speakers=n_holdout,
                                                verbose=False)

                model, hist = train_1d_arcface(
                    X_tr, y_tr, X_v, y_v, cfg, n_spk,
                    ckpt=f"{ckpt_dir}/m_1d_arcface_{tag}.keras")

                emb, y_test, _ = load_test_clean_embeddings(model, mu, sd, cfg)
                df = evaluate_full_table4(emb, y_test, n_values=n_values,
                                          label=f"1D+ArcFace {tag}",
                                          threshold_mode='eer_on_test')
                rec = dict(frames=n_frames, n_mfcc=n_mfcc,
                           params=model.count_params(),
                           input_B=input_bytes(n_frames, n_mfcc),
                           train_min=round((time.time() - t0) / 60, 1))
                for n in n_values:
                    v = df[df['n'] == n]['eer'].values
                    rec[f'eer_n{n}'] = float(v[0]) if len(v) else np.nan
                rows.append(rec)
                if verbose:
                    print(df.to_string(index=False))
            except Exception as e:
                print(f"!! {tag} failed: {type(e).__name__}: {e}")
                rows.append(dict(frames=n_frames, n_mfcc=n_mfcc,
                                 params=np.nan,
                                 input_B=input_bytes(n_frames, n_mfcc),
                                 train_min=np.nan))

    out = pd.DataFrame(rows)
    print(f"\n{'=' * 72}\nFRONT-END SWEEP — 1D-CNN + ArcFace\n{'=' * 72}")
    print(out.to_string(index=False))
    print("\ninput_B is the float32 input tensor in bytes; the deployed "
          "firmware\nallocates 4,160 B for the 80x13 setting.")
    return out


def summarize_choice(sweep_df, chosen=(80, 13), n=1):
    """Report what the chosen front end costs and buys, relative to the grid.

    Prints the accuracy gain per additional KB of input, which is the form the
    justification should take in the paper: 80x13 is defensible if the points
    below it lose accuracy sharply and the points above it gain little per KB.
    """
    col = f'eer_n{n}'
    if col not in sweep_df.columns:
        print(f"{col} not in sweep results")
        return
    df = sweep_df.dropna(subset=[col]).copy()
    base = df[(df.frames == chosen[0]) & (df.n_mfcc == chosen[1])]
    if base.empty:
        print(f"chosen point {chosen} not in the sweep")
        return
    b_eer = float(base[col].iloc[0])
    b_bytes = int(base['input_B'].iloc[0])

    df['d_eer_pp'] = (df[col] - b_eer) * 100      # percentage points
    df['d_KB'] = (df['input_B'] - b_bytes) / 1024
    df['pp_per_KB'] = np.where(df['d_KB'] != 0,
                               -df['d_eer_pp'] / df['d_KB'], np.nan)

    print(f"\nReference: {chosen[0]}x{chosen[1]} — EER(n={n}) "
          f"{b_eer * 100:.2f}%, input {b_bytes:,} B")
    print(df[['frames', 'n_mfcc', 'input_B', col, 'd_eer_pp', 'd_KB',
              'pp_per_KB']].to_string(index=False))
    print("\npp_per_KB: EER percentage points gained per extra KB of input.")
    print("A small value above the reference means extra input buys little.")
    return df


# ============================================================================
# The control experiment
# ============================================================================

def compare_on_rich_input(cfg_abl: SVConfig, Xa_tr, ya_tr, Xa_v, ya_v,
                          Xa_os, ya_os, mu_a, sd_a, n_spk,
                          n_values=(1, 8, 16),
                          ckpt="/content/drive/MyDrive/THESIS/thesis_cache"
                               "m_1d_arcface_fbank300.keras"):
    """Train the COMPACT extractor on the 300x80 filterbank input.

    Reuses the arrays already produced for the ECAPA ablation, so this costs
    one short training run and no new feature extraction.

    Read the result against ECAPA on the same input:
      * EdgeSV improves a lot  -> "more context helps everything"; the ECAPA
        result is not evidence about architecture, and the paper's claim needs
        rewording.
      * EdgeSV improves little -> the compact model has already saturated the
        information in the small representation; ECAPA's gain is specific to
        its need for temporal context. This is the strong version of the claim.
    """
    print(f"\n{'=' * 68}\n1D-CNN + ArcFace on 300x80 filterbank "
          f"(control for the ECAPA ablation)\n{'=' * 68}")
    model, hist = train_1d_arcface(Xa_tr, ya_tr, Xa_v, ya_v, cfg_abl, n_spk,
                                   ckpt=ckpt)
    emb, y_test, _ = load_test_clean_embeddings(model, mu_a, sd_a, cfg_abl)
    df = evaluate_full_table4(emb, y_test, n_values=n_values,
                              label='1D+ArcFace (300x80 fbank)',
                              threshold_mode='eer_on_test')
    print(df.to_string(index=False))
    print(f"\nparams: {model.count_params():,}  |  input: "
          f"{input_bytes(cfg_abl.N_FRAMES, cfg_abl.N_FEAT):,} B float32")
    return model, df
