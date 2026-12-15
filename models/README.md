# Models and checkpoints

The final MAVKA — RUKOPYS pipeline uses four fine-tuned models. Model weights are
**not** stored in this repository (they are several GB); they are kept on the team's
Google Drive and loaded by the submission notebooks.

| Stage | Model | Base checkpoint | Fine-tuning | Validation result | Notebook |
|---|---|---|---|---|---|
| 1. Detection | DocLayout-YOLO (YOLOv10) | [`juliozhao/DocLayout-YOLO-DocStructBench`](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench) | full, 50 epochs, 1 class `region` | F1 0.889 (IoU ≥ 0.5) | [00](../notebooks/00_region_detection.ipynb) |
| 2. Classification | Qwen3-VL-4B + LoRA | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | LoRA, 4-bit base, 224 px crops | accuracy 0.881, macro-F1 0.884 | [10](../notebooks/10_qwen_classification.ipynb) |
| 3a. Text lines | TrOCR-large | [`Hukyl/trocr-large-uk-handwritten`](https://huggingface.co/Hukyl/trocr-large-uk-handwritten) | full, 4 epochs on 17,779 gold lines | CER 0.0905 (handwritten 0.0829) | [09](../notebooks/09_trocr.ipynb) |
| 3b. Formulas, tables | Qwen3-VL-8B + QLoRA | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | QLoRA r=64, 3 epochs on 2,518 regions | formula CER 0.226, table CER 0.955 | [11](../notebooks/11_formula_table_qwen3VL8B_qLoRA.ipynb) |

Images and graphs are not transcribed: they keep their box and type with empty text.

## Checkpoints used by the final submission

| Model | Location in Google Drive | Notes |
|---|---|---|
| Detector | `best.pt` | SHA-256 `2c4f64810fe020deb7d19e13513d8c588cdbe73a7f762503125e35eb9a110b65`, checked by the notebook |
| Classifier | `rukopys_qwen_classifier_t4_224_v1/checkpoints/step_000350` | LoRA adapter only; the base model downloads from Hugging Face |
| TrOCR | `rukopys_trocr/trocr_large_gold/final` | full model + processor (~2.2 GB); best checkpoint, step 2500 |
| Formula/table | `rukopys_ft_qwen3vl8b_v1/best_adapter` + `infer_formula_table.py` | QLoRA adapter and its inference module |

Ask the team for access; shared folders must be added to your Drive with
*Add shortcut to My Drive*. No public download location is provided.

## Inference settings (submission v2, Kaggle 0.87316)

- **Detector:** image sizes 1024, 1280 and 1536; boxes fused with Weighted Boxes Fusion (IoU 0.55); kept at confidence ≥ 0.25.
- **Classifier:** greedy, one label out of seven; batched only after checking it gives the same labels as one-by-one inference.
- **TrOCR:** beam search with 4 beams, length penalty 1.0, max 192 tokens, fp16; repetition loops trimmed.
- **Qwen3-VL-8B:** 4-bit on GPUs with less than 40 GB; crops expanded by 4%.

## Licenses

- DocLayout-YOLO: see its [repository](https://github.com/opendatalab/DocLayout-YOLO) (built on Ultralytics / YOLOv10).
- Qwen3-VL: see the license on each model's Hugging Face page.
- `Hukyl/trocr-large-uk-handwritten`: Apache-2.0.
- The fine-tuned weights are trained on RUKOPYS and also inherit the dataset's terms (CC BY 4.0; some sources are provided under data-sharing agreements for academic research). See [`data/README.md`](../data/README.md).

## Earlier experiments

The first pipeline used base Qwen3-VL-4B for classification **and** transcription
(notebooks [02](../notebooks/02_qwen_baseline.ipynb)–[06](../notebooks/06_detector_integration.ipynb), Kaggle 0.57763).
A multitask QLoRA pilot on 64 regions improved classification but worsened
transcription. A first TrOCR attempt with `kazars24/trocr-base-handwritten-ru` failed
(byte-level English tokenizer; notebook [08](../notebooks/08_trocr_fail.ipynb)).
