# Handwritten to Data — MAVKA team

End-to-end understanding of Ukrainian handwritten documents: from a page image to structured regions (bounding box, region type and text).

**Final result:** Kaggle score **0.87316** on the [Handwritten to Data](https://www.kaggle.com/competitions/handwritten-to-data/) competition, up from **0.57763** for our first integrated pipeline.

## Team

| Name | GitHub | Role |
|---|---|---|
| Daryna Shevchuk | [@dasha-pn](https://github.com/dasha-pn) | Region classification (Qwen3-VL-4B + LoRA), formula and table transcription (Qwen3-VL-8B + QLoRA), first Qwen pipeline and submission |
| Marharyta Paduchak | [@marharytapaduchak](https://github.com/marharytapaduchak) | EDA and data preparation, TrOCR fine-tuning, end-to-end pipeline integration and Kaggle submission v1 |
| Viktoriya Kibyeryeva | [@vi-kibereva](https://github.com/vi-kibereva) | Region detection (DocLayout-YOLO), inference experiments, error analysis, Kaggle submission v2 |

## Problem and motivation

Ukrainian handwritten documents contain valuable information, but much of it remains difficult to access and process automatically. Unlike printed text, handwriting varies significantly in style, legibility, spelling and document structure. Historical documents, mathematical expressions, tables and mixed-content pages make recognition even more challenging.

Traditional OCR systems often struggle with handwritten Ukrainian text and complex page layouts. Recognizing individual words is not enough: a complete document understanding system must also locate meaningful regions, identify their content types and preserve the original text.

The task, defined by the Kaggle competition, has three parts:

1. **Region detection:** find document regions and predict their bounding boxes.
2. **Region classification:** label each region as `handwritten`, `printed`, `annotation`, `formula`, `table`, `image` or `graph`.
3. **Transcription:** read the text, keeping original spelling and punctuation; formulas as LaTeX, tables as rows of `|`-separated cells; images and graphs get empty text.

**Input:** a page image (scan or phone photo). **Output:** a list of regions per page, each with `bbox`, `type` and `text`.

## Data

The project uses the [RUKOPYS dataset](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys), published by the Ukrainian Catholic University for the competition.

### Dataset overview

EDA of the human-annotated training split:

| Statistic | Value |
|---|---:|
| Document pages | 1,330 |
| Annotated regions | 25,651 |
| Document sources | 4 |
| Region categories | 7 |
| Regions with non-empty transcription | 25,376 |
| Median regions per page | 20 |
| Median transcription length | 30 characters |

| Source | Pages |
|---|---:|
| School | 682 |
| Dictation | 359 |
| University | 162 |
| Archive | 127 |

### Region distribution

| Region type | Count | Percentage |
|---|---:|---:|
| Handwritten | 21,577 | 84.12% |
| Formula | 2,892 | 11.27% |
| Annotation | 554 | 2.16% |
| Printed | 308 | 1.20% |
| Table | 142 | 0.55% |
| Image | 119 | 0.46% |
| Graph | 59 | 0.23% |

Handwritten text accounts for 84% of all regions, while tables and graphs are rare. This imbalance is why we report per-class results and not only overall accuracy.

### Splits and data versions

- **Train** (1,330 pages, human labels) is used for fine-tuning and validation. Every model uses its own **page-level** split, so no page appears in both training and validation of the same model (details in each model's section). These splits are not shared between models; see the caveat in [Inference-time experiments](#inference-time-experiments).
- **Silver** (8,930 pages, automatic labels) is not used in the final models.
- **Test**: 385 pages in dataset version **v2.7**. Dataset **v3.0** (21 Nov 2026) re-annotated the test split and removed 3 duplicate pages; Kaggle now scores **382** pages. Our submission notebooks download v2.7 and write the CSV for the current 382-page Kaggle list.

EDA confirmed that all 25,651 bounding boxes pass coordinate and image-boundary checks. Full details: [data/README.md](data/README.md) and [notebooks/07_rukopys_eda.ipynb](notebooks/07_rukopys_eda.ipynb).

## Approach

Our first pipeline used a single vision-language model (Qwen3-VL-4B) to classify and transcribe every region, and scored 0.57763. Handwritten transcription was the bottleneck (raw CER above 70%, 218 responses cut off by the token limit). The final pipeline therefore routes each region type to a specialized model:

```
page image
  └─ 1. DocLayout-YOLO (3 scales + WBF)        → region boxes
       └─ 2. Qwen3-VL-4B + LoRA (classifier)   → region type
            ├─ handwritten / printed / annotation → 3a. TrOCR-large (fine-tuned, beam search)
            ├─ formula / table                    → 3b. Qwen3-VL-8B + QLoRA
            └─ image / graph                      → empty text
                 └─ 4. structured output: bbox · type · text per region → Kaggle CSV
```

### Step 1: Region detection — DocLayout-YOLO

- **Initialization:** `doclayout_yolo_docstructbench_imgsz1024.pt` from [`juliozhao/DocLayout-YOLO-DocStructBench`](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench).
- **Fine-tuning:** one class-agnostic class (`region`), 50 epochs at image size 1024, batch size 2, AdamW.
- **Split:** page filenames shuffled with seed 42; 80% train (1,064 pages), 20% validation (266 pages). Pages from the same writer or archival fund may appear on both sides.
- **Validation result** (IoU ≥ 0.5): **F1 0.889**, precision 0.890, recall 0.888 at confidence 0.35 (the F1-optimal threshold).
- **Final inference setting:** the model runs at three image sizes (1024, 1280, 1536 px); boxes are merged with Weighted Boxes Fusion (IoU 0.55) and kept at confidence ≥ 0.25.

Notebooks: [00_region_detection](notebooks/00_region_detection.ipynb), [13_experiments](notebooks/13_experiments.ipynb).

### Step 2: Region classification — Qwen3-VL-4B + LoRA

- **Model:** [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) in 4-bit, with a LoRA adapter (checkpoint `step_000350`).
- **Input:** each crop is letterboxed onto a 224 × 224 canvas; the prompt asks for exactly one of the seven labels.
- **Split:** page-disjoint; validation on a class-balanced set of 503 crops.
- **Validation result:** accuracy **0.881**, macro-F1 **0.884**.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| handwritten | 0.96 | 0.74 | 0.84 |
| printed | 0.71 | 0.93 | 0.81 |
| formula | 0.96 | 0.97 | 0.96 |
| table | 1.00 | 0.90 | 0.95 |
| annotation | 0.82 | 0.96 | 0.88 |
| image | 0.97 | 0.75 | 0.85 |
| graph | 1.00 | 0.83 | 0.91 |

Notebook: [10_qwen_classification](notebooks/10_qwen_classification.ipynb).

### Step 3a: Text lines — TrOCR-large

- **Base model:** [`Hukyl/trocr-large-uk-handwritten`](https://huggingface.co/Hukyl/trocr-large-uk-handwritten) (TrOCR-large with a character-level Cyrillic tokenizer). Its zero-shot CER on our validation lines was **0.156**.
- **Data:** line crops of `handwritten`, `printed` and `annotation` regions with `language=uk` and `legibility=legible` from the gold train split (dataset v2.7); 4 px padding; labels normalized like the competition metric. Page-level split with seed 42: **17,779** training lines, **4,333** validation lines.
- **Training:** 4 epochs, learning rate 2e-5, cosine schedule, effective batch 16 (4 × 4 accumulation), fp16, gradient checkpointing, mild augmentation on 35% of lines (rotation ±2°, brightness/contrast, blur, JPEG). Best checkpoint chosen by validation CER (step 2500). One Colab T4, about 5 hours.
- **Loss fix:** in the transformers version we used, `VisionEncoderDecoderModel` computes its loss with `ForCausalLMLoss`, which shifts the labels a second time. Training therefore uses its own next-token cross-entropy (`OCRTrainer` in the notebook). A check before training confirms the loss is low on the untrained model.
- **Inference:** greedy decoding in submission v1; beam search (4 beams, length penalty 1.0) in submission v2. Repetition loops (a letter block repeated 8+ times) are trimmed.

| Validation lines (greedy) | Lines | CER |
|---|---:|---:|
| All | 4,333 | **0.0905** |
| Handwritten | 4,203 | **0.0829** |
| Annotation | 69 | 0.4015 |
| Printed | 61 | 0.4774 |

Notebooks: [09_trocr](notebooks/09_trocr.ipynb) (final). [08_trocr_fail](notebooks/08_trocr_fail.ipynb) keeps the failed first attempt (`kazars24/trocr-base-handwritten-ru`, whose byte-level English tokenizer and the double-shifted loss gave validation CER ≈ 0.85) for transparency. Line crops can be prepared locally with [scripts/make_crops_mac.py](scripts/make_crops_mac.py).

### Step 3b: Formulas and tables — Qwen3-VL-8B + QLoRA

- **Model:** [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) with a QLoRA adapter (rank 64, alpha 128, dropout 0.05, LoRA also on the vision tower), 3 epochs, effective batch 16.
- **Data:** 2,518 gold formula/table regions for training, 124 for checkpoint selection (dev); silver data not used.
- **Output:** formulas as LaTeX, tables as rows of `|`-separated cells. Crops are expanded by 4% at inference.
- **Result** (per-region CER on the 244 labeled formula/table regions of the HF test split, detector boxes; the checkpoint was chosen on dev, test was evaluated once):

| Class | Regions | Zero-shot CER | Fine-tuned CER |
|---|---:|---:|---:|
| Formula | 197 | 0.4325 | **0.2257** |
| Table | 13 | 1.8796 | **0.9547** |

Notebook: [11_formula_table_qwen3VL8B_qLoRA](notebooks/11_formula_table_qwen3VL8B_qLoRA.ipynb).

### Step 4: Integration and submission

The submission notebooks run the four steps on all test pages. Each step saves its results to Google Drive, so an interrupted Colab session continues where it stopped. The CSV is validated (every expected page present, valid JSON, valid types, boxes inside the image) before download. On a Colab T4 a full run takes about 10 hours, mostly classification and the 8B model.

Notebooks: [RUKOPYS_12_kaggle_submission](notebooks/RUKOPYS_12_kaggle_submission.ipynb) (v1), [14_kaggle_submission_v2](notebooks/14_kaggle_submission_v2.ipynb) (v2, final), [15_examples](notebooks/15_examples.ipynb) (visualized predictions).

## Results

### Kaggle leaderboard

Score = 0.15 · Detection F1 + 0.05 · Class accuracy + 0.30 · (1 − region CER) + 0.50 · (1 − Page CER).

| Submission | Pipeline | Kaggle score |
|---|---|---:|
| v0 (baseline) | DocLayout-YOLO (1024 px, conf 0.25) → base Qwen3-VL-4B classifies and transcribes every region | 0.57763 |
| v1 | + Qwen3-VL-4B LoRA classifier, TrOCR-large for text lines, Qwen3-VL-8B QLoRA for formulas/tables | 0.81322 |
| **v2 (final)** | v1 + 3-scale detection with WBF + TrOCR beam search | **0.87316** |

Routing each region type to a specialized fine-tuned model gave the largest gain (+0.236); inference-time changes added a further +0.060.

### Inference-time experiments

Selected on a 60-page subset of the train split, stratified by source (seed 42), with our re-implementation of the competition score:

| Configuration | Score | Page CER | Region CER | Det F1 | Cls Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v1 pipeline (1024 px, conf 0.25, NMS 0.70, greedy TrOCR) | 0.87322 | 0.14844 | 0.12444 | 0.95181 | 0.83992 |
| + tighter NMS (0.45) | 0.87622 | 0.14433 | 0.12226 | 0.95375 | 0.83996 |
| + TrOCR beam search (4 beams) | 0.89001 | 0.13811 | 0.08665 | 0.95375 | 0.83996 |
| + 3-scale detection with WBF (conf 0.30) | **0.90274** | **0.13205** | **0.05591** | **0.95440** | **0.84749** |

**Leakage caveat:** these 60 pages come from the train split, and each model was trained on its own ~80% of that split, so most of the pages were seen in training. Absolute scores are therefore inflated (0.873 here vs 0.813 on Kaggle for the same pipeline). We used this subset only to choose settings; the gain of the chosen settings was confirmed on the Kaggle leaderboard (0.81322 → 0.87316). The final submission keeps fused boxes at conf 0.25.

### Error analysis

From oracle ablations on the same 60 pages (best pipeline, Page CER 0.132):

- The remaining Page CER splits roughly evenly between layout/detection errors (≈ 0.066) and recognition errors (≈ 0.062).
- The largest single layout error is text predicted inside regions the metric ignores (non-Ukrainian text, illegible scribbles, labels inside graphs), ≈ 0.025; then missed boxes (≈ 0.013) and reading order (≈ 0.006).
- University pages are the hardest (Page CER ≈ 0.34 vs ≈ 0.03 on dictation): dense marginalia and formulas written partly in LaTeX style and partly as plain text.
- TrOCR confuses similar Cyrillic letters (и/й, т/м) and sometimes loops; the 8B model has minor LaTeX formatting mismatches; tables remain almost unreadable (CER ≈ 0.95).

## Limitations

- **Compute:** 3 detection scales, two vision-language models and 4-beam search make inference slow (≈ 10 h for the test set on a free Colab T4).
- **Classifier:** recall for handwritten crops is 0.74 on the balanced validation set, and on the test set it labels far more regions as `formula` (1,003 vs 230 in the labels) and `printed` than expected. Wrong text-type labels cost class accuracy but not text, since all text types go to TrOCR.
- **Tables:** transcription of tables is far from usable.
- **Reading order:** top-to-bottom sorting struggles with multi-column pages and margin notes.
- **Cascading errors:** a box that is missed or clipped cannot be recovered by later steps.
- **Evaluation:** the models use different train/validation splits, so we have no shared held-out set for the whole pipeline; Kaggle is our only clean end-to-end measurement. Page-level splits also do not guarantee writer independence.

## Quick start

The models are trained and run in Google Colab notebooks (GPU required). The repository package holds shared data and submission utilities with tests.

```bash
git clone https://github.com/marharytapaduchak/mavka-rukopys && cd mavka-rukopys
make setup      # creates .venv, installs dependencies and pre-commit hooks
make test       # runs the unit tests
```

To reproduce the final submission, open [notebooks/14_kaggle_submission_v2.ipynb](notebooks/14_kaggle_submission_v2.ipynb) in Colab and follow its first cell. It needs these model folders in Google Drive (add shared folders via *Add shortcut to My Drive*):

| Folder / file | Contents |
|---|---|
| `best.pt` | DocLayout-YOLO weights (SHA-256 `2c4f6481…b65`, checked by the notebook) |
| `rukopys_qwen_classifier_t4_224_v1/checkpoints/step_000350` | classifier LoRA adapter |
| `rukopys_trocr/trocr_large_gold/final` | fine-tuned TrOCR-large |
| `rukopys_ft_qwen3vl8b_v1/best_adapter` + `infer_formula_table.py` | formula/table QLoRA adapter and inference module |

## Reproducibility

- **Seeds:** 42 for all splits and sampling.
- **Data:** RUKOPYS **v2.7** (commit `8217bf9a51…`) for training and test images; the CSV is written for the current Kaggle list of 382 pages.
- **Environment:** Colab, Python 3.13, NVIDIA T4. The notebooks pin `transformers>=4.57,<5` in their first cell (this differs from `requirements.txt`, which is used only for the local utilities). After installing packages, restart the Colab session; on a new machine the first cell also removes Colab's old `torchao`, which breaks `peft`.
- **Resumability:** every inference step caches its results on Drive; rerunning the cells continues from the last saved page or batch.
- **Hugging Face:** set an `HF_TOKEN` Colab secret; anonymous downloads of the 8B base model can take 40 minutes.

## Development

- Reusable code lives in [`src/rukopys/`](src/rukopys/); notebooks import from it where possible. Conventions: [notebooks/README.md](notebooks/README.md).
- Lint: `make lint` (pre-commit, also run in GitHub Actions). Tests: `make test`.
- Contribution workflow: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

### Notebooks

| Notebook | Purpose |
|---|---|
| [00_region_detection](notebooks/00_region_detection.ipynb) | Fine-tune and evaluate DocLayout-YOLO |
| [01_prepare_data](notebooks/01_prepare_data.ipynb) | Crops, manifests and train/validation split for the Qwen pipeline |
| [02_qwen_baseline](notebooks/02_qwen_baseline.ipynb) | Base Qwen3-VL-4B on validation regions |
| [03_train_qwen](notebooks/03_train_qwen.ipynb) | Multitask QLoRA pilot (classification + transcription) |
| [04_evaluate_qwen](notebooks/04_evaluate_qwen.ipynb) | Baseline vs pilot adapter, error review |
| [05_experiments](notebooks/05_experiments.ipynb), [05-qwen-baseline-and-sft](notebooks/05-qwen-baseline-and-sft.ipynb) | Prompt and fine-tuning experiments |
| [06_detector_integration](notebooks/06_detector_integration.ipynb) | Detector + Qwen pipeline, submission v0 (0.57763) |
| [07_rukopys_eda](notebooks/07_rukopys_eda.ipynb) | Exploratory data analysis |
| [08_trocr_fail](notebooks/08_trocr_fail.ipynb) | First TrOCR attempt (failed, kept for transparency) |
| [09_trocr](notebooks/09_trocr.ipynb) | Final TrOCR-large fine-tuning |
| [10_qwen_classification](notebooks/10_qwen_classification.ipynb) | Qwen3-VL-4B LoRA region classifier |
| [11_formula_table_qwen3VL8B_qLoRA](notebooks/11_formula_table_qwen3VL8B_qLoRA.ipynb) | Qwen3-VL-8B QLoRA for formulas and tables |
| [RUKOPYS_12_kaggle_submission](notebooks/RUKOPYS_12_kaggle_submission.ipynb) | Full pipeline, submission v1 (0.81322) |
| [13_experiments](notebooks/13_experiments.ipynb) | Inference-time experiments and error analysis |
| [14_kaggle_submission_v2](notebooks/14_kaggle_submission_v2.ipynb) | Final pipeline, submission v2 (0.87316) |
| [15_examples](notebooks/15_examples.ipynb) | Visualized predictions for the poster and defense |

## AI usage

- **Claude (Anthropic)** was used by Marharyta Paduchak to write and debug the TrOCR training notebooks (08, 09), the crop script and the submission notebook v1 (RUKOPYS_12): choosing the base model, finding the tokenizer and double-shifted loss problems, fixing Colab environment issues. It was also used for the poster pipeline diagram and for drafting this README. All training runs, submissions and reported numbers were produced and checked by the team.
- **[Daryna Shevchuk: list the AI tools you used and for what.]**
- **[Viktoriya Kibyeryeva: list the AI tools you used and for what.]**

## Contribution statement

| Member | Contribution | Responsible for |
|---|---|---|
| Daryna Shevchuk | 33.3% | Qwen3-VL-4B pipeline, prompts and QLoRA pilot; LoRA region classifier; Qwen3-VL-8B QLoRA for formulas and tables; submission v0 |
| Marharyta Paduchak | 33.3% | EDA and data preparation; TrOCR-large fine-tuning; end-to-end integration of all models; submission v1 |
| Viktoriya Kibyeryeva | 33.3% | DocLayout-YOLO detector; inference-time experiments (NMS, WBF, beam search) and error analysis; submission v2; result visualizations |

All members agree with the above distribution.

## License and citation

| | License | Notes |
|---|---|---|
| Code (this repo) | MIT — see [`LICENSE`](LICENSE) | |
| Data | See [`data/README.md`](data/README.md) | RUKOPYS is CC BY 4.0; images from some sources are provided under data-sharing agreements for academic research |
| Trained models | Inherit the data's terms and the base models' licenses | See [`models/README.md`](models/README.md) |
| Text / poster / slides | CC BY 4.0 | Attribute this repo if reused |

Citing this project: [`CITATION.cff`](CITATION.cff). Citing the dataset: [`data/README.md`](data/README.md).

## Acknowledgments

Built from [`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template). Thanks to the course instructors and our mentor Yaroslav Prytula for feedback throughout the semester.

- [RUKOPYS](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys) dataset and the Handwritten to Data competition by the Ukrainian Catholic University and partners.
- [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO) (Zhao et al., 2024, arXiv:2410.12628), built on YOLOv10 and Ultralytics.
- [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) by the Qwen team, Alibaba.
- [TrOCR](https://arxiv.org/abs/2109.10282) (Li et al., 2021) and the Ukrainian checkpoint [Hukyl/trocr-large-uk-handwritten](https://huggingface.co/Hukyl/trocr-large-uk-handwritten).
- [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302) (Solovyev et al., 2019).
