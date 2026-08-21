"""
sv_pretrained.py
============================================================================
Evaluate the PRETRAINED VoxCeleb ECAPA-TDNN (SpeechBrain
`speechbrain/spkrec-ecapa-voxceleb`) on the SAME LibriSpeech test-clean
protocol used for EdgeSV, TinySV and the from-scratch ECAPA:
the same 40 speakers, the same 2620 utterances, the same trial construction,
n = 1 / 8 / 16, via evaluate_full_table4().

WHY THIS IS THE UPPER BOUND
---------------------------
This model is trained on VoxCeleb2 (5,994 speakers / 1.09M utterances, with
MUSAN + RIR augmentation) and uses its own 80-dim filterbank front end at its
own natural utterance length. Nothing trained on train-clean-100 can beat it.
It answers: "what does state-of-the-art speaker verification achieve on THIS
test set?" — as distinct from the from-scratch row, which answers "does
architecture alone explain the gap when training data is held constant?"

MATCHING THE PROTOCOL EXACTLY
-----------------------------
evaluate_full_table4 builds trials from (embeddings, labels) with a fixed
seed, so the trials are identical as long as y_test is identical — i.e. the
same utterances in the same order with the same speaker indices.

load_test_clean_features() streams test-clean, SKIPS any utterance shorter
than the duration gate, groups by speaker in first-seen order, and labels
speakers by their index in that order. load_test_clean_audio() below
reproduces that logic line for line — including running the same feature
extraction inside the same try/except purely so that any utterance which
would have been skipped there is also skipped here. Without that, a single
divergent skip shifts every label and the two tables stop being comparable.

TWO OPERATING POINTS ARE REPORTED
---------------------------------
  full    : whole utterance, the model's natural operating point. This is the
            true ceiling.
  cropped : the same 0.8 s (cfg.N_FRAMES * hop) window the CNNs see. This
            isolates how much of the gap is due to input duration rather than
            architecture or training data — worth having, because the
            from-scratch ECAPA's weakness on 80-frame input is the central
            question.

USAGE (Colab)
-------------
    !pip install -q speechbrain
    from sv_pretrained import evaluate_pretrained_ecapa
    df_full, df_crop = evaluate_pretrained_ecapa(cfg, mfcc_mean, mfcc_std)
============================================================================
"""

import numpy as np

from sv_common import (SVConfig, extract_features_from_audio,
                       evaluate_full_table4)

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


# ============================================================================
# Audio loader that mirrors load_test_clean_features() utterance-for-utterance
# ============================================================================

def load_test_clean_audio(mfcc_mean, mfcc_std, cfg: SVConfig,
                          random_crop=False, max_seconds=None):
    """Stream test-clean and return RAW AUDIO in the same order/labelling as
    load_test_clean_features().

    mfcc_mean / mfcc_std are not applied to the audio — they are passed only
    so the feature extraction that decides skips is byte-identical.

    Returns: audio_list (list of float32 arrays at cfg.SAMPLE_RATE),
             y_test (N,), n_speakers
    """
    if load_dataset is None:
        raise RuntimeError("datasets not installed.")
    import librosa
    from collections import defaultdict

    print("Loading LibriSpeech test-clean audio (matching feature-path skips)...")
    test_dataset = load_dataset("openslr/librispeech_asr", "clean",
                                split="test", streaming=True,
                                trust_remote_code=True)

    min_sec = max(1.0, 0.9 * cfg.N_FRAMES * cfg.HOP_LENGTH / cfg.SAMPLE_RATE)
    test_speaker_data = defaultdict(list)
    for sample in test_dataset:
        sid = str(sample['speaker_id'])
        try:
            audio_array = sample['audio']['array']
            sr = sample['audio']['sampling_rate']
            if len(audio_array) / sr < min_sec:
                continue
            # run the SAME extraction so identical utterances are skipped;
            # the result is discarded
            _ = extract_features_from_audio(audio_array, sr, cfg,
                                            random_crop=random_crop)
            audio = np.asarray(audio_array, dtype=np.float32)
            if sr != cfg.SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=sr,
                                         target_sr=cfg.SAMPLE_RATE)
            if max_seconds is not None:
                audio = audio[:int(max_seconds * cfg.SAMPLE_RATE)]
            test_speaker_data[sid].append(audio)
        except Exception:
            continue

    speaker_ids = list(test_speaker_data.keys())
    audio_list, y_test = [], []
    for i, sid in enumerate(speaker_ids):
        for a in test_speaker_data[sid]:
            audio_list.append(a)
            y_test.append(i)
    y_test = np.array(y_test, dtype=np.int32)
    print(f"Test audio: {len(audio_list)} utterances from "
          f"{len(speaker_ids)} speakers")
    return audio_list, y_test, len(speaker_ids)


# ============================================================================
# Pretrained embedding extraction
# ============================================================================

def _load_speechbrain_ecapa(savedir="/content/pretrained_ecapa"):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", savedir=savedir)


def pretrained_embeddings(audio_list, cfg: SVConfig, mode="full",
                          model=None, batch_size=16, verbose=True):
    """L2-normalised 192-dim embeddings from the pretrained VoxCeleb ECAPA.

    mode='full'    : whole utterance (natural operating point).
    mode='cropped' : centre crop of cfg.N_FRAMES * HOP_LENGTH samples, i.e.
                     the same ~0.8 s window the CNN models see.

    Batching pads to the longest item in the batch and passes wav_lens so
    SpeechBrain masks the padding — without that, padding leaks into the
    attentive pooling and quietly degrades the embeddings.
    """
    import torch
    if model is None:
        model = _load_speechbrain_ecapa()

    crop_len = cfg.N_FRAMES * cfg.HOP_LENGTH   # 80 * 160 = 12800 = 0.8 s
    prepared = []
    for a in audio_list:
        if mode == "cropped":
            if len(a) > crop_len:
                start = (len(a) - crop_len) // 2
                a = a[start:start + crop_len]
            elif len(a) < crop_len:
                a = np.pad(a, (0, crop_len - len(a)), mode='wrap')
        prepared.append(torch.from_numpy(np.asarray(a, dtype=np.float32)))

    embs = []
    for i in range(0, len(prepared), batch_size):
        chunk = prepared[i:i + batch_size]
        lengths = torch.tensor([len(c) for c in chunk], dtype=torch.float32)
        maxlen = int(lengths.max())
        batch = torch.zeros(len(chunk), maxlen)
        for j, c in enumerate(chunk):
            batch[j, :len(c)] = c
        rel_lens = lengths / maxlen          # SpeechBrain wants relative lengths
        with torch.no_grad():
            e = model.encode_batch(batch, wav_lens=rel_lens)   # (B, 1, 192)
        embs.append(e.squeeze(1).cpu().numpy())
        if verbose and (i // batch_size) % 20 == 0:
            print(f"  {i}/{len(prepared)}")

    emb = np.concatenate(embs, axis=0).astype(np.float32)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    return emb


# ============================================================================
# Public entry point
# ============================================================================

def evaluate_pretrained_ecapa(cfg: SVConfig, mfcc_mean, mfcc_std,
                              n_values=(1, 8, 16), modes=("full", "cropped"),
                              savedir="/content/pretrained_ecapa"):
    """Table 4 rows for the pretrained VoxCeleb ECAPA on test-clean.

    Returns a dict {mode: DataFrame}. Same 40 speakers, same trials, same
    scoring as every other row in the table — only the embedding extractor
    differs, which is the point.
    """
    audio_list, y_test, n_spk = load_test_clean_audio(mfcc_mean, mfcc_std, cfg)
    model = _load_speechbrain_ecapa(savedir)

    out = {}
    for mode in modes:
        label = (f"ECAPA-TDNN (VoxCeleb pretrained, "
                 f"{'full utterance' if mode == 'full' else '0.8s crop'})")
        print(f"\n{'=' * 68}\n{label}\n{'=' * 68}")
        emb = pretrained_embeddings(audio_list, cfg, mode=mode, model=model)
        df = evaluate_full_table4(emb, y_test, n_values=n_values,
                                  label=label, threshold_mode='eer_on_test')
        print(df.to_string(index=False))
        out[mode] = df

    print("\nNOTE: this model is trained on VoxCeleb2 (5,994 speakers / 1.09M "
          "utterances\nwith MUSAN + RIR augmentation) and uses an 80-dim "
          "filterbank front end.\nReport it as the practical ceiling, clearly "
          "labelled as not matched-pipeline.")
    return out
