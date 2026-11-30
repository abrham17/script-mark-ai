# Implementation Guide: Modular 4-Track Handwritten Exam & OCR Pipeline

This document specifies how to implement the **OCR and AI-assisted handwritten exam evaluation pipeline** inside `scriptmark` (on the `dev` branch) as **four independent, contract-coupled modules**:

1. **OCR Pipeline (`src/ocr/`)** — Image preprocessing and handwriting text extraction.
2. **OCR Evaluation (`src/ocr_eval/`)** — Independent accuracy and error evaluation of OCR outputs against verified text.
3. **AI Exam Evaluation (`src/exam_grader/`)** — Independent text-based exam grading (text standardization, TF-IDF baseline, sentence embeddings, rubric concept matching).
4. **AI Evaluation Assessment (`src/grader_eval/`)** — Independent evaluation of AI grading accuracy against human marks/concepts and cross-condition OCR error propagation.

Scope is strictly the **offline/local evaluation pipeline**—no web UI, user accounts, or database server.

---

## 1. Decoupled Architecture & File Contracts

Modules never import each other's internal Python functions. They communicate exclusively through versioned **CSV/JSON file contracts** so every track can be built, tested, and executed independently using mock fixtures if upstream data is not ready yet.

```mermaid
flowchart LR
    IMG["data/raw_images"] --> T1["1. OCR Pipeline (src/ocr)"]
    T1 --> C_OCR["results/ocr_outputs.csv"]

    ANNOT["data/annotations.csv"] --> T2["2. OCR Evaluation (src/ocr_eval)"]
    C_OCR --> T2
    T2 --> OUT_OCR["results/ocr_eval_summary.csv"]

    RUB["data/questions_rubrics.json"] --> T3["3. AI Exam Grader (src/exam_grader)"]
    ANNOT --> T3
    C_OCR --> T3
    T3 --> C_AI["results/ai_predictions.csv"]

    ANNOT --> T4["4. AI Evaluation Assessment (src/grader_eval)"]
    C_AI --> T4
    T4 --> OUT_AI["results/ai_eval_and_propagation.csv"]
```

---

## 2. Technology Stack (Local & Open-Source)

All models run locally so handwritten scripts never leave the machine and experiments stay deterministic.

| Track | Recommended Package(s) | Purpose |
| :--- | :--- | :--- |
| Shared / Testing | Python `3.10+`, `pandas`, `numpy`, `pytest` | Data loading, schema validation, unit tests |
| 1. OCR Pipeline | `opencv-python`, `Pillow`, `pytesseract` (+ Tesseract), `easyocr`, `paddleocr`, `transformers` (`microsoft/trocr-base-handwritten`) | Deterministic image preprocessing and >= 2 local OCR/HTR engines |
| 2. OCR Evaluation | `jiwer`, `scipy`, `matplotlib` | Exact `CER`, `WER`, latency aggregation, Wilcoxon tests, OCR error analysis |
| 3. AI Exam Grader | Python `re`, `unicodedata`, `scikit-learn`, `sentence-transformers`, `torch` (`all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5`) | Meaning-preserving normalization, TF-IDF baseline, semantic similarity, weighted rubric concept matching |
| 4. AI Evaluation Assessment | `scikit-learn`, `scipy`, `matplotlib`, `seaborn` | `MAE`, `RMSE`, Spearman $\rho$, concept `Precision/Recall/F1`, human agreement, $\Delta\text{MAE}$ propagation, significance tests |

---

## 3. Target Repository Layout

```text
scriptmark/
├── README.md
├── requirements.txt
├── docs/
│   └── plan/
│       ├── 01-how-to-implement.md
│       ├── 02-experiments-and-metrics.md
│       └── 03-independent-workstreams.md
├── data/
│   ├── raw_images/                  # Anonymized cropped answer images (e.g., Q01_S001.png)
│   ├── questions_rubrics.json       # Questions, max marks, model answers, weighted concepts
│   └── annotations.csv              # Ground-truth transcripts, human marks, concept labels
├── src/
│   ├── common/
│   │   ├── config.py                # Seeds, shared paths, schema constants
│   │   └── io_schemas.py            # CSV/JSON schema validators
│   ├── ocr/                         # Track 1: OCR only
│   │   ├── preprocess.py            # Deterministic OpenCV preprocessing
│   │   ├── engines.py               # Unified OCR adapters (Tesseract, EasyOCR, PaddleOCR, TrOCR)
│   │   └── run_ocr.py               # CLI -> writes results/ocr_outputs.csv
│   ├── ocr_eval/                    # Track 2: Evaluation of OCR only
│   │   ├── metrics.py               # CER, WER, edit-operation counts
│   │   ├── error_patterns.py        # Negation drops, numeric/keyword corruption checks
│   │   └── run_ocr_eval.py          # CLI -> writes results/ocr_eval_*.csv & figures
│   ├── exam_grader/                 # Track 3: AI evaluation of the exam (text-in -> score-out)
│   │   ├── text_norm.py             # Meaning-preserving text standardization (+ naive ablation)
│   │   ├── lexical_scorer.py        # TF-IDF + cosine similarity baseline
│   │   ├── semantic_scorer.py       # Sentence-embedding cosine similarity
│   │   ├── rubric_matcher.py        # Concept detection + weighted combined scorer
│   │   └── run_grader.py            # CLI -> writes results/ai_predictions.csv
│   └── grader_eval/                 # Track 4: Evaluation of AI evaluation + error propagation
│       ├── agreement.py             # Inter-annotator human agreement (MAE, r, kappa)
│       ├── scoring_metrics.py       # MAE, RMSE, Spearman rho, concept P/R/F1
│       ├── error_propagation.py     # GT vs Prep-OCR vs Raw-OCR delta-MAE & Wilcoxon tests
│       └── run_grader_eval.py       # CLI -> writes results/ai_eval_*.csv & figures
├── experiments/
│   └── run_all.py                   # Optional thin wrapper invoking Tracks 1 -> 2 -> 3 -> 4
├── results/                         # Generated CSVs, figures, and run_manifest.json
└── tests/
    ├── fixtures/                    # Mock ocr_outputs.csv & ai_predictions.csv for independent dev
    ├── test_ocr.py
    ├── test_ocr_eval.py
    ├── test_exam_grader.py
    └── test_grader_eval.py
```

---

## 4. Shared Data Contracts

Freeze these schemas first so all 4 tracks run independently from Day 1.

### 4.1 Input Contract 1: `data/questions_rubrics.json`
```json
[
  {
    "question_id": "Q01",
    "subject": "Operating Systems",
    "question_text": "Explain why virtual memory uses page tables and what happens during a page fault.",
    "max_marks": 5.0,
    "model_answer": "Page tables map virtual addresses to physical frames. When a referenced page is not in physical memory, a page fault trap occurs, and the OS loads the missing page from disk before restarting the instruction.",
    "rubric_concepts": [
      {
        "concept_id": "Q01_C1",
        "description": "Maps virtual addresses to physical memory frames",
        "weight": 0.35
      },
      {
        "concept_id": "Q01_C2",
        "description": "Page fault triggers when the requested page is not currently in RAM",
        "weight": 0.35
      },
      {
        "concept_id": "Q01_C3",
        "description": "Operating system loads the page from secondary storage and resumes execution",
        "weight": 0.30
      }
    ]
  }
]
```

### 4.2 Input Contract 2: `data/annotations.csv`
| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `str` | Unique ID (e.g., `Q01_S001`) |
| `question_id` | `str` | Foreign key to `questions_rubrics.json` |
| `split` | `str` | `dev` (calibration only) or `test` (held-out evaluation) |
| `image_path` | `str` | Relative path inside `data/raw_images/` |
| `answer_category` | `str` | `correct_literal`, `correct_paraphrase`, `partial`, `incorrect_negated`, `incorrect_offtopic` |
| `gt_text` | `str` | Human-verified ground-truth transcription |
| `human_score_1` | `float` | Raw mark from Annotator 1 (`0` to `max_marks`) |
| `human_score_2` | `float` | Raw mark from Annotator 2 (`0` to `max_marks`) |
| `human_score_norm` | `float` | Mean consensus score normalized to `[0.0, 1.0]` |
| `concept_labels_json` | `str` | JSON dict mapping each `concept_id` to `0` or `1` |

### 4.3 Track 1 Output Contract: `results/ocr_outputs.csv`
| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `str` | Matches `annotations.csv` |
| `engine` | `str` | e.g., `tesseract`, `easyocr`, `paddleocr`, `trocr_handwritten` |
| `image_condition` | `str` | `raw` or `preprocessed` |
| `recognized_text` | `str` | Extracted raw OCR string |
| `latency_ms` | `float` | Per-image inference time in milliseconds |

### 4.4 Track 3 Output Contract: `results/ai_predictions.csv`
| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `str` | Matches `annotations.csv` |
| `question_id` | `str` | Matches `questions_rubrics.json` |
| `text_source` | `str` | `gt_text`, `ocr_raw_<engine>`, or `ocr_prep_<engine>` |
| `norm_mode` | `str` | `meaning_preserving` or `naive` |
| `scorer` | `str` | `lexical_tfidf_word`, `lexical_tfidf_char`, `semantic_<model>`, `semantic_rubric_<model>` |
| `pred_score_norm` | `float` | Bounded score in `[0.0, 1.0]` |
| `pred_concepts_json` | `str` | JSON dict mapping `concept_id` to `0` or `1` (empty `{}` for non-rubric scorers) |
| `evidence_json` | `str` | JSON dict of matched spans and per-concept cosine similarities |

> **Privacy Rule:** Crop out student names, IDs, and headers before placing images in `data/raw_images/`. Never commit real personal student identifiers or model weights.

---

## 5. Module-by-Module Implementation Steps

### Track 1: OCR Pipeline (`src/ocr/`)
1. Implement `preprocess_image(image_path: Path) -> np.ndarray`:
   - Crop borders $\rightarrow$ grayscale $\rightarrow$ mild bilateral/median denoise $\rightarrow$ CLAHE contrast normalization $\rightarrow$ adaptive thresholding $\rightarrow$ deskew $\rightarrow$ optional horizontal projection line segmentation for line-level HTR engines like TrOCR.
2. Implement `BaseOCRRunner` adapters for >= 2 local engines (`tesseract`, `easyocr`, `paddleocr`, `trocr`).
3. CLI `python -m src.ocr.run_ocr --annotations data/annotations.csv --out results/ocr_outputs.csv` iterates through every image under both `raw` and `preprocessed` conditions and writes `results/ocr_outputs.csv`.

### Track 2: Evaluation of the OCR Part (`src/ocr_eval/`)
1. Join `results/ocr_outputs.csv` with `data/annotations.csv` on `sample_id` (`gt_text`, `answer_category`).
2. Compute `CER` and `WER` (plus character/word substitutions, deletions, insertions) for every `(sample_id, engine, image_condition)`.
3. Run paired Wilcoxon signed-rank tests (`raw` vs. `preprocessed` per engine) and categorize systematic OCR defects (negation drops, numeric/symbol distortions, merged/missing lines).
4. CLI `python -m src.ocr_eval.run_ocr_eval --ocr results/ocr_outputs.csv --annotations data/annotations.csv --out-dir results/` works standalone with either real Track 1 output or `tests/fixtures/mock_ocr_outputs.csv`.

### Track 3: AI Evaluation of the Exam (`src/exam_grader/`)
1. **Text Standardization (`text_norm.py`):** Repair hyphenated line wraps, normalize Unicode/whitespace, and preserve negations (`not`, `no`, `never`, `n't`, `without`, `cannot`), digits/units, and technical terms. Also expose `norm_mode="naive"` (blind stopword removal) for ablation.
2. **Lexical Baseline (`lexical_scorer.py`):** TF-IDF cosine similarity (`word` 1–2 grams and `char_wb` 3–5 grams) mapped to `[0.0, 1.0]`.
3. **Semantic Similarity (`semantic_scorer.py`):** Local `SentenceTransformer` encoding (`normalize_embeddings=True`) of standardized student text and `model_answer`, computing cosine similarity clipped to `[0.0, 1.0]`.
4. **Rubric Concept Matching (`rubric_matcher.py`):** Split student text into sentences/clauses, match each clause against each `rubric_concept["description"]`, check negation polarity mismatch on the best-matching span, threshold at $\tau$ (calibrated on `split == "dev"`), compute weighted rubric coverage $S_{\text{rubric}}$, and combine:
   $$S_{\text{comb}} = \operatorname{clip}\!\left(\alpha \cdot S_{\text{sem}} + (1 - \alpha) \cdot S_{\text{rubric}},\; 0.0,\; 1.0\right)$$
5. CLI `python -m src.exam_grader.run_grader --rubrics data/questions_rubrics.json --annotations data/annotations.csv --ocr results/ocr_outputs.csv --out results/ai_predictions.csv` (note: `--ocr` is optional so Track 3 runs immediately on `gt_text` alone!).

### Track 4: Evaluation of the AI Evaluation Part (`src/grader_eval/`)
1. **Human Agreement (`agreement.py`):** Compute human-human `MAE`, Pearson $r$, Spearman $\rho$, and concept-label Cohen's $\kappa$ from `data/annotations.csv`.
2. **Clean-Text Grading Evaluation (`scoring_metrics.py`):** Filter `ai_predictions.csv` for `text_source == "gt_text"` on `split == "test"`, compute `MAE`, `RMSE`, Spearman $\rho$ overall and by `answer_category`, concept `Precision/Recall/F1`, and normalization ablation impact.
3. **Error Propagation (`error_propagation.py`):** Compare `gt_text` vs. `ocr_prep_<engine>` vs. `ocr_raw_<engine>` across all scorers on identical test samples to compute $\Delta\text{MAE}$ and paired Wilcoxon signed-rank $p$-values.
4. CLI `python -m src.grader_eval.run_grader_eval --predictions results/ai_predictions.csv --annotations data/annotations.csv --out-dir results/` works standalone with either real Track 3 output or `tests/fixtures/mock_ai_predictions.csv`.
