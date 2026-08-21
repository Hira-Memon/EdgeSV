# ============================================================================
# ECAPA-TDNN — drop-in additions to sv_driver.ipynb
# Everything else (Cells 1, 2, 4, 6) stays EXACTLY as-is. These cells reuse the
# same cfg, X_train/X_val/y_train/y_val, mfcc_mean/mfcc_std, NUM_SPEAKERS,
# val_embs, and the same evaluate_full_table4 path as your four models.
# Put sv_ecapa.py next to sv_common.py / sv_models.py.
# ============================================================================

# ---- add to Cell 1 (imports) ----
from sv_ecapa import train_ecapa_arcface, train_ecapa_softmax

# CAPACITY KNOB (the ONE ECAPA-specific choice; nothing else in the pipeline
# changes). 128 = tiny (~0.53M params), 256 = small (~1.58M, default),
# 512 = paper-scale (~5.25M). Embedding dim stays cfg.EMBEDDING_DIM (64).
ECAPA_CHANNELS = 256


# ---- add to Cell 3 (training) : ArcFace is the standard ECAPA recipe ----
models['ECAPA + ArcFace'], histories['ECAPA + ArcFace'] = train_ecapa_arcface(
    X_train, y_train, X_val, y_val, cfg, NUM_SPEAKERS, channels=ECAPA_CHANNELS)
# Optional parity row with the softmax baselines:
# models['ECAPA + Softmax'], histories['ECAPA + Softmax'] = train_ecapa_softmax(
#     X_train, y_train, X_val, y_val, cfg, NUM_SPEAKERS, channels=ECAPA_CHANNELS)

# Cell 4 (loss curves), Cell 5 (val_embs), Cell 6 (reload), Cell 7 (Table 4),
# and Cell 8 (save) all pick ECAPA up automatically because they iterate over
# `models` / `histories`. No changes needed there.

# ---- add ECAPA's save name to Cell 8's SAVE_NAMES dict ----
# 'ECAPA + ArcFace': 'dvector_ecapa_arcface.keras',
# 'ECAPA + Softmax': 'dvector_ecapa_softmax.keras',


# ============================================================================
# If you'd rather run ECAPA STANDALONE (without rerunning the other four),
# this self-contained block reproduces the identical eval on test-clean:
# ============================================================================
def run_ecapa_only(cfg, X_train, y_train, X_val, y_val, mfcc_mean, mfcc_std,
                   NUM_SPEAKERS, channels=256, head='arcface'):
    import numpy as np
    from sv_common import (load_test_clean_embeddings, evaluate_full_table4,
                           combine_table4)
    train_fn = train_ecapa_arcface if head == 'arcface' else train_ecapa_softmax
    model, history = train_fn(X_train, y_train, X_val, y_val, cfg,
                              NUM_SPEAKERS, channels=channels)

    # same test-clean protocol as all four models (unseen speakers, TRAIN stats)
    emb_test, y_test, _ = load_test_clean_embeddings(
        model, mfcc_mean, mfcc_std, cfg)

    name = f'ECAPA + {"ArcFace" if head=="arcface" else "Softmax"}'
    df_eer = evaluate_full_table4(emb_test, y_test, n_values=(1, 8, 16, 64),
                                  label=name, threshold_mode='eer_on_test')

    # global-tau (validation) variant, mirroring Cell 7
    def l2(e): return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
    Xv = X_val[..., np.newaxis] if model.input_shape[-1] == 1 else X_val
    emb_val = l2(model.predict(Xv, batch_size=128, verbose=0))
    df_val = evaluate_full_table4(emb_test, y_test, n_values=(1, 8, 16, 64),
                                  label=name, threshold_mode='global_tau',
                                  emb_val=emb_val, y_val=y_val)
    return model, history, df_eer, df_val

# usage:
# model, history, df_eer, df_val = run_ecapa_only(
#     cfg, X_train, y_train, X_val, y_val, mfcc_mean, mfcc_std,
#     NUM_SPEAKERS, channels=ECAPA_CHANNELS, head='arcface')
