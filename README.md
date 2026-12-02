# EdgeSV: A TinyML Speaker Verification System

Code and trained models for the EdgeSV paper (submitted to *Electronics*): a
~20K-parameter 1D-CNN speaker embedding extractor trained with AAM-softmax on
LibriSpeech, compared against a TinySV-inspired 2D-CNN baseline, and deployed fully
on-device on an Arduino Nano 33 BLE Sense (PDM mic → MFCC → INT8 model → cosine
decision).

Earlier experiments, superseded versions, the ECAPA-TDNN study and older
deployments are on the [`misc`](../../tree/misc) branch (an exact copy of the repo
as of 2026-10-28, also tagged `pre-cleanup-2026-10-28`).

## Where each result comes from

| Paper | Folder |
|---|---|
| Sec. 3–4: architecture (Table 1), comparison of the four extractors (Tables 2–3) | `scripts/comparative_study_refactored/` — start with `REFACTOR_GUIDE.md`. `sv_models.py` defines all four models. The EdgeSV row of Table 2 comes from `scripts/quantization_compact_mode/`. |
| Sec. 4.5.3: 1D vs 2D CNN on Dogs-vs-Cats (Table 4) | `scripts/1D_2D_Dogs_Cats/` |
| Sec. 5.2: FP32 vs full-integer INT8 and compact mode vs max-similarity (Table 5) | `scripts/quantization_compact_mode/edgesv_quantization_compact_mode.ipynb` — three EdgeSV training runs (seeds 42, 1, 7), each scored in FP32 and full-integer INT8 (FP32 I/O), with max-similarity and compact-mode scoring on identical trials. Per-seed results in the `*_raw.csv` files next to it. |
| Sec. 5.2.3: model size (Table 6) | `scripts/sv_ondevice/step2_quantize.ipynb`, `scripts/comparative_study_refactored/sv_inference_timing.ipynb` |
| Sec. 5.3: on-device memory and latency (Tables 7–8) | `scripts/sv_ondevice/` — `step1_identify_keras.ipynb` → `step2_quantize.ipynb` → `sv_ondevice.ino`. Header pairs for each model in `edgeSV/` and `tinySV/`; measured results in `deployment_report_both.txt`. |
| Appendix A: MFCC front-end sweep (Table A1, Figure A1) | `scripts/mfcc_size_study/` — `sv_driver_SWEEP_STUDY.ipynb` (Cell 8a) holds the run behind Table A1; `pareto_by_n.py` draws Figure A1. |
| Trained models | `model/sweep_models/` — the four comparison models and the twelve sweep configurations (Keras). |
| Trained models behind Table 5 and the EdgeSV row of Table 2 | `model/edgesv_seeds/`: the three EdgeSV models (seeds 42, 1, 7) evaluated in `scripts/quantization_compact_mode/`. Load with `keras.models.load_model(path, compile=False)`. |

## Running

Notebooks were run on Google Colab. Each one installs its dependencies in its first
cell (`tensorflow`, `librosa`, `datasets`, `scikit-learn`, `pandas`) and imports the
`sv_*.py` modules from `/content/drive/MyDrive`, so copy the `.py` files from the
same folder there first. Data is LibriSpeech `train-clean-100` / `test-clean`,
streamed from Hugging Face (`openslr/librispeech_asr`) and cached to Google Drive.

The sketch needs the `ArduTFLite` library. To switch between EdgeSV and TinySV,
copy the matching `sv_model.h` + `sv_constants.h` pair next to `sv_ondevice.ino`.
