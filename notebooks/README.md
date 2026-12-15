# Notebooks

All experiments of the MAVKA — RUKOPYS project. The final pipeline is
DocLayout-YOLO (detection) → Qwen3-VL-4B + LoRA (classification) → TrOCR-large
for text lines / Qwen3-VL-8B + QLoRA for formulas and tables → Kaggle CSV.
Results are summarized in the [main README](../README.md).

## Overview

| Notebook | Purpose | Key result | Runs on |
|---|---|---|---|
| [00_region_detection](00_region_detection.ipynb) | Fine-tune and evaluate DocLayout-YOLO; produces `best.pt` | Validation F1 0.889 (IoU ≥ 0.5) | GPU |
| [01_prepare_data](01_prepare_data.ipynb) | Crops, manifests and page-disjoint split for the Qwen pipeline | 1,062 / 268 pages | CPU |
| [02_qwen_baseline](02_qwen_baseline.ipynb) | Base Qwen3-VL-4B on validation regions | Classification accuracy 91.9% | GPU |
| [03_train_qwen](03_train_qwen.ipynb) | Multitask QLoRA pilot (classification + transcription), 64 regions | Smoke test of the training pipeline | GPU |
| [04_evaluate_qwen](04_evaluate_qwen.ipynb) | Base model vs pilot adapter, error review | Pilot improved classification, worsened text | GPU |
| [05_experiments](05_experiments.ipynb) | Prompt experiments on the same validation data | — | GPU |
| [05-qwen-baseline-and-sft](05-qwen-baseline-and-sft.ipynb) | Earlier baseline and fine-tuning experiments | — | GPU |
| [06_detector_integration](06_detector_integration.ipynb) | Detector + Qwen pipeline, submission v0 | Kaggle 0.57763 | GPU |
| [07_rukopys_eda](07_rukopys_eda.ipynb) | Exploratory data analysis and split checks | 25,651 regions, 84% handwritten | CPU |
| [08_trocr_fail](08_trocr_fail.ipynb) | First TrOCR attempt (`kazars24/trocr-base-handwritten-ru`); failed, kept for transparency | Validation CER ≈ 0.85 | Colab T4 |
| [09_trocr](09_trocr.ipynb) | Final TrOCR-large fine-tuning (`Hukyl/trocr-large-uk-handwritten`) | Validation CER 0.0905 (handwritten 0.0829) | Colab T4 |
| [10_qwen_classification](10_qwen_classification.ipynb) | Qwen3-VL-4B LoRA region classifier | Accuracy 0.881, macro-F1 0.884 | Colab T4 |
| [11_formula_table_qwen3VL8B_qLoRA](11_formula_table_qwen3VL8B_qLoRA.ipynb) | Qwen3-VL-8B QLoRA for formulas and tables | Formula CER 0.43 → 0.23 | Colab L4 |
| [RUKOPYS_12_kaggle_submission](RUKOPYS_12_kaggle_submission.ipynb) | Full pipeline, submission v1 | Kaggle 0.81322 | Colab T4 |
| [13_experiments](13_experiments.ipynb) | Inference-time experiments (NMS, beam search, multi-scale WBF) and error analysis | Local score 0.873 → 0.903 (train-split pages) | Colab T4 |
| [14_kaggle_submission_v2](14_kaggle_submission_v2.ipynb) | Final pipeline, submission v2 | **Kaggle 0.87316** | Colab T4 |
| [15_examples](15_examples.ipynb) | Visualized predictions for the poster and defense | — | Colab |

To reproduce the final result, run notebook 14. It needs the trained models
from notebooks 00, 09, 10 and 11 (paths listed in its first cells and in the
main README's Quick start).

## Running the Colab notebooks (08–15)

1. Choose a GPU runtime. A T4 works for everything; the Qwen models run much
   faster on an L4 or A100, which have native bf16.
2. Run the first cell (packages), then **Runtime → Restart session**, then the
   remaining cells in order. Never use "Run all" for the first run: the restart
   after installing packages is required.
3. On every **new** Colab machine (after a disconnect or a runtime change), run
   the first cell again. It also removes Colab's preinstalled `torchao`, which
   makes `peft` refuse to load.
4. Shared model folders must be added to your Drive with
   *Add shortcut to My Drive*, otherwise the notebooks cannot find them.
5. Add an `HF_TOKEN` Colab secret: anonymous downloads of the 4B and 8B base
   models are slow.
6. Long inference steps save their results to Google Drive. After an
   interruption, rerun the same cells; they continue from the last saved page
   or batch.

The notebooks pin `transformers>=4.57,<5`. Transformers 5.x is not compatible.

## Conventions

1. **Keep reusable logic in `src/rukopys/`.** Notebooks document experiments and import shared functions from the package where possible. `src/core.py` remains a compatibility wrapper for older imports.

2. **Start with the goal and inputs.** Write conclusions after inspecting the results. Use English and a consistent team voice.

3. **Place imports and configuration near the beginning.** Install dependencies in a separate first cell, not in the middle of the analysis.

4. **Preserve saved artifacts.** Local notebooks (00–07) store data, checkpoints and predictions under `src/work/`; Colab notebooks (08–15) store them on Google Drive. Reuse compatible completed results and resume interrupted work where supported.

5. **Separate different experiments.** Changes to models, training settings, prompts or inference policies require a distinct run name or output directory. Do not overwrite previous results.

6. **Check before committing.** Local notebooks: run `Restart & Run All`; cached results may be reused. Colab GPU notebooks: commit the executed version from the real run, with its outputs.

7. **Commit useful notebook outputs.** Keep concise metrics, tables and representative figures. Store datasets, predictions and model weights outside the repository.

8. **Coordinate notebook editing.** One editor per notebook at a time, to avoid JSON merge conflicts.

9. **Separate training, validation and test roles.** Train on the training partition and choose configurations on validation. Use the test set only for the final submission. Each model has its own page-level split, so a page used to validate one model may have been used to train another: report end-to-end results from the Kaggle leaderboard.

10. **Describe results accurately.** Distinguish smoke tests from full training, cached results from new computations, local approximate scores from Kaggle scores, and CSV validity from OCR quality.
