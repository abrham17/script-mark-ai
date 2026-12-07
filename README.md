# ScriptMark (`script-mark-ai`)

Offline, contract-decoupled four-track benchmarking suite for **Optical Character Recognition (OCR/HTR)**, **meaning-preserving text standardization**, **automated short-answer grading (ASAG)**, and **cross-stage OCR-to-grading error propagation**.

---

## Repository Structure

```text
.
├── data/                # Committed synthetic & starter corpora + dataset manifest (HF corpora fetched locally)
├── experiments/         # Unified end-to-end experiment runner (experiments/run_all.py)
├── results/             # Committed summary/eval CSVs, statistical tests, calibration JSONs, and PNG plots
├── scripts/             # Dataset download, synthetic scan builder, and empirical IAM-CER noise injection
├── src/
│   ├── common/          # Canonical CSV/JSON schema validators, config constants, shared non-parametric stats
│   ├── ocr/             # Track 1: OpenCV multi-condition preprocessing + Tesseract, RapidOCR, TrOCR runners
│   ├── ocr_eval/        # Track 2: Exact Levenshtein CER/WER, 7-class defect taxonomy, paired Wilcoxon tests
│   ├── exam_grader/     # Track 3: Text normalization, 12 lexical/dense/cross-encoder/rubric/supervised scorers
│   └── grader_eval/     # Track 4: Human inter-annotator agreement, MAE/RMSE/F1, Holm-adjusted propagation
├── tests/               # 83 automated unit & integration tests + decoupled contract fixtures
├── README.md
└── requirements.txt
```

> **Note on `results/`:** Only lightweight evaluation summaries, statistical test outputs, metadata/calibration JSONs, and diagnostic 300 DPI PNG figures are committed under `results/`. Raw per-sample prediction dumps (`ai_predictions.csv`, up to 135 MB) and `results/lsa_backend/` caches are excluded via `.gitignore` and can be regenerated locally with Track 3 or `experiments/run_all.py`.

---

## Datasets & Hugging Face Sources

This benchmark evaluates across **two external Hugging Face datasets** (downloaded locally at runtime, not committed to git) and **two synthetic corpora** (committed directly under `data/`):

### 1. External Hugging Face Datasets *(Not Committed — Fetch Locally)*

- **Real Cursive Handwriting OCR — [`Teklia/IAM-line`](https://huggingface.co/datasets/Teklia/IAM-line)**
  - Source URL: https://huggingface.co/datasets/Teklia/IAM-line (`data/validation.parquet`, non-commercial research/educational license; Marti & Bunke, 2002).
  - Evaluation subset: **60 writer-diverse handwritten line crops** (`12 dev / 48 test`, extracted locally to `data/real_ocr/`).
- **Real Dual-Graded CS Short-Answer Exams — [`nkazi/MohlerASAG`](https://huggingface.co/datasets/nkazi/MohlerASAG)**
  - Source URL: https://huggingface.co/datasets/nkazi/MohlerASAG (`data/raw-oe-00001.parquet`, `CC-BY-4.0`; Mohler, Bunescu & Mihalcea, 2011).
  - Full corpus: **2,273 University of North Texas Data Structures answers** across **81 questions** with two independent human graders, partitioned cleanly by question into **`21 dev` questions (`589` rows)** and **`60 unseen test` questions (`1,684` rows)** under `data/real_asag/`.

Checksum provenance (`parquet_sha256`) and split counts for both Hugging Face corpora are pinned in [`data/real_datasets_manifest.json`](data/real_datasets_manifest.json).

### 2. Synthetic Benchmark Corpora *(Committed in `data/`)*

- **De-Leaked Multi-Concept Synthetic Corpus (`data/synthetic/`):** **40** balanced PIL-rendered exam answers (`8 dev / 32 test` across 2 multi-concept questions and 5 categories: `correct_literal`, `correct_paraphrase`, `partial`, `incorrect_negated`, `incorrect_offtopic`; 50% clean / 50% degraded with skew, shadow gradients, and salt speckle). Regenerable byte-identically via `scripts/build_synthetic_corpus.py --target synthetic`.
- **Starter Smoke Fixture (`data/` + `data/raw_images/`):** **6** deterministic PIL-rendered items (`2 dev / 4 test`; see `data/raw_images/SYNTHETIC_NOTICE.md`) used for fast contract checks and unit tests.

---

## Quickstart & CLI Usage

### 1. Environment Installation

Requires Python 3.12+ and the system `tesseract-ocr` (`5.3.4` with English traineddata) binary on `PATH`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Fetch External Hugging Face Datasets (Locally into `data/`)

```bash
.venv/bin/python -m scripts.fetch_real_datasets --iam-limit 60
```

*(Optional)* Regenerate synthetic scans deterministically:

```bash
.venv/bin/python -m scripts.build_synthetic_corpus --target project
.venv/bin/python -m scripts.build_synthetic_corpus --target synthetic
```

### 3. Execute Pipelines

**Run full synthetic or starter pipeline (`Track 1 -> Track 2 -> Track 3 -> Track 4`):**

```bash
.venv/bin/python -m experiments.run_all \
  --annotations data/synthetic/annotations.csv \
  --rubrics data/questions_rubrics.json \
  --images-dir data/synthetic/raw_images \
  --out-dir results/synthetic \
  --engines tesseract rapidocr \
  --conditions raw preprocessed \
  --semantic-models semantic_minilm semantic_minilm_l12 semantic_bge_small \
  --include-cross-encoder --include-supervised --split test
```

**Run real `Teklia/IAM-line` 3x3 OCR benchmark (`Track 1 + Track 2`):**

```bash
.venv/bin/python -m src.ocr.run_ocr \
  --annotations data/real_ocr/annotations.csv \
  --images-dir data/real_ocr/raw_images \
  --out results/real_ocr/ocr_outputs.csv \
  --engines tesseract rapidocr trocr_handwritten \
  --conditions raw prep_gray prep_binary

.venv/bin/python -m src.ocr_eval.run_ocr_eval \
  --ocr results/real_ocr/ocr_outputs.csv \
  --annotations data/real_ocr/annotations.csv \
  --out-dir results/real_ocr
```

**Run clean `MohlerASAG` 12-scorer benchmark and empirical `IAM-CER` error propagation (`Track 3 + Track 4`):**

```bash
# Inject empirical IAM CER profiles into MohlerASAG transcripts
.venv/bin/python -m scripts.inject_empirical_ocr_noise \
  --annotations data/real_asag/annotations.csv \
  --ocr-summary results/real_ocr/ocr_eval_summary.csv \
  --out data/real_asag/empirical_ocr_outputs.csv \
  --profile-out data/real_asag/empirical_ocr_profile.json

# Score across scorers & evaluate error propagation
.venv/bin/python -m src.exam_grader.run_grader \
  --annotations data/real_asag/annotations.csv \
  --rubrics data/real_asag/questions_rubrics.json \
  --ocr data/real_asag/empirical_ocr_outputs.csv \
  --out results/real_asag/ai_predictions.csv \
  --semantic-models semantic_minilm semantic_bge_small \
  --include-supervised

.venv/bin/python -m src.grader_eval.run_grader_eval \
  --predictions results/real_asag/ai_predictions.csv \
  --annotations data/real_asag/annotations.csv \
  --rubrics data/real_asag/questions_rubrics.json \
  --out-dir results/real_asag --split test
```

*(Note: After caching Hugging Face snapshots locally, export `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for strictly offline execution.)*

### 4. Automated Test Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Validates all **83** unit and integration tests (schema invariants, deskew/binarization edge cases, exact Levenshtein ties, symmetric explicit/implicit negation gating, dev-only fitting isolation, and zero cross-track Python imports via AST inspection).

---

## Verified Key Benchmark Findings

- **OCR Preprocessing Regime Reversal:** On authentic cursive lines (`Teklia/IAM-line`, $n=60$), unthresholded `raw` `microsoft/trocr-small-handwritten` achieves **`0.0252`** CER (`0.0666` WER, zero omissions), while OpenCV `prep_binary` (`0.1386`) and `prep_gray` (`0.2762`) significantly degrade `TrOCR` ($p_{\text{Holm}} < 10^{-7}$), and classical `Tesseract` (`0.3682–0.4263` CER) / `RapidOCR` (`0.5937–0.6049` CER) omit 47–58/60 lines. On degraded synthetic scans ($n=40$), preprocessing instead rescues `Tesseract` from `2.3062` to **`0.0171`** CER ($p_{\text{Holm}} = 0.0316$).
- **ASAG Accuracy vs. Negation Polarity Safety (`nkazi/MohlerASAG`, $n=1,684$ unseen test answers; Human ceiling: $\text{MAE}=0.1402$, $\rho=0.5545$):** Dev-fitted `supervised_ridge` (`0.1292` MAE), zero-shot `BAAI/bge-small-en-v1.5` (`0.1676` MAE), and calibrated `semantic_rubric_minilm` (`0.1829` MAE, single-concept $F_1=0.8819$) outperform `TF-IDF word` (`0.6057` MAE, $p_{\text{Holm}} < 10^{-240}$). However, ungated `bge-small` (`+0.4205` to `+0.8620` bias) and `supervised_ridge` (`+0.4582` Mohler bias) inflate marks on explicit negations, whereas symmetric polarity-gated `semantic_rubric_minilm` limits negated error to **`0.1166`** MAE (`Mohler`) and **`0.0942`** MAE (`0.0312` for `rubric_only_minilm` on synthetic).
- **OCR Error Propagation ($\Delta\text{MAE}$):** At low real-handwriting CER (`iam_trocr_handwritten raw`, `0.0218` realized CER), score distortion stays small (`+0.0084` Ridge, `+0.0153` BGE-small, `+0.0230` `semantic_rubric_minilm`), whereas higher classical handwriting CER (`0.37–0.60`) collapses cosine-thresholded rubric matching (`+0.4530` to `+0.5824` $\Delta\text{MAE}$, all 60 primary tests $p_{\text{Holm}} < 10^{-4}$).
