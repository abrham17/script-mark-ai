# 4-Member Work Division (`dev` Branch)

This document defines the concrete 4-person task division across the four independent tracks in `scriptmark`. Because shared schemas (`src/common/config.py`, `src/common/io_schemas.py`) and mock contract fixtures (`tests/fixtures/`) are already on `dev`, all four people can start immediately in parallel without waiting on each other.

---

## 1. Quick Division Summary

| Slot | Member | Track & Scope | Directory | Branch off `dev` | Immediate Inputs | Outputs Produced |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Person 1** | *TBD* | **OCR** (preprocessing + local OCR extraction) | `src/ocr/` | `feat/track1-ocr` | `data/raw_images/`, `data/annotations.csv` (`sample_id`, `image_path`) | `results/ocr_outputs.csv` |
| **Person 2** | *TBD* | **Evaluation of the OCR** (`CER`, `WER`, tests, defect logs) | `src/ocr_eval/` | `feat/track2-ocr-eval` | `data/annotations.csv` (`gt_text`), `tests/fixtures/mock_ocr_outputs.csv` (later `results/ocr_outputs.csv`) | `results/ocr_eval_*.csv` & OCR figures |
| **Person 3** | *TBD* | **AI Evaluation of the Exam** (normalization, TF-IDF, embeddings, rubric matching) | `src/exam_grader/` | `feat/track3-exam-grader` | `data/questions_rubrics.json`, `data/annotations.csv` (`gt_text`), optional `results/ocr_outputs.csv` | `results/ai_predictions.csv` |
| **Person 4** | *TBD* | **Evaluation of the AI Evaluation** (human agreement, `MAE`/`RMSE`/`P`/`R`/`F1`, $\Delta\text{MAE}$ propagation) | `src/grader_eval/` | `feat/track4-grader-eval` | `data/annotations.csv`, `tests/fixtures/mock_ai_predictions.csv` (later `results/ai_predictions.csv`) | `results/ai_eval_*.csv` & scoring/propagation figures |

---

## 2. Detailed Responsibilities Per Person

### Person 1 — OCR (`src/ocr/`, `feat/track1-ocr`)
* **Implements:** Deterministic OpenCV image preprocessing and local OCR/HTR engine adapters (`tesseract`, `easyocr`, `paddleocr`, `trocr`) running on `data/raw_images/`.
* **Runs:** Every image under both `raw` and `preprocessed` conditions.
* **Outputs:** Writes `results/ocr_outputs.csv` validated against `load_and_validate_ocr_outputs` in `src/common/io_schemas.py`.
* **Tests:** `tests/test_ocr.py` (image preprocessing shape/type checks, adapter contract checks, schema output round-trip).

### Person 2 — Evaluation of the OCR (`src/ocr_eval/`, `feat/track2-ocr-eval`)
* **Starts immediately:** Uses `data/annotations.csv` (`gt_text`) + `tests/fixtures/mock_ocr_outputs.csv` to build and test the evaluation suite right away, then swaps in real `results/ocr_outputs.csv` once Person 1 finishes.
* **Implements:** `CER` and `WER` computation, character/word edit counts, latency summaries, `raw` vs. `preprocessed` paired Wilcoxon signed-rank tests, and OCR error logs (negation drops, numeric distortions, split/merged words, skipped lines).
* **Outputs:** `results/ocr_eval_summary.csv`, per-sample OCR metrics, and OCR error charts.
* **Tests:** `tests/test_ocr_eval.py` (exact `CER`/`WER` values on known reference/hypothesis string pairs).

### Person 3 — AI Evaluation of the Exam (`src/exam_grader/`, `feat/track3-exam-grader`)
* **Starts immediately:** Works directly on `gt_text` from `data/annotations.csv` + `data/questions_rubrics.json` with zero dependency on OCR images.
* **Implements:**
  1. Meaning-preserving text standardization (`meaning_preserving` vs. `naive` ablation mode),
  2. TF-IDF + cosine similarity lexical baseline,
  3. Sentence-embedding cosine similarity (`all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5`),
  4. Weighted rubric concept matching and bounded combined scoring (calibrating $\tau$ and $\alpha$ exclusively on `split == "dev"`).
* **Outputs:** Writes `results/ai_predictions.csv` validated against `load_and_validate_ai_predictions` (first on `gt_text`, and later also on `results/ocr_outputs.csv` rows).
* **Tests:** `tests/test_exam_grader.py` (negation preservation in normalizer, bounded `[0.0, 1.0]` scores, empty-string handling, rubric concept determinism).

### Person 4 — Evaluation of the AI Evaluation (`src/grader_eval/`, `feat/track4-grader-eval`)
* **Starts immediately:** Uses `data/annotations.csv` + `tests/fixtures/mock_ai_predictions.csv` to build and verify the full evaluation suite immediately, then swaps in real `results/ai_predictions.csv` once Person 3 finishes.
* **Implements:**
  1. Inter-annotator human agreement (`human_score_1` vs. `human_score_2` MAE, Pearson $r$, Spearman $\rho$, concept Cohen's $\kappa$),
  2. Scoring accuracy metrics (`MAE`, `RMSE`, Spearman $\rho$) overall and per `answer_category`,
  3. Rubric concept detection (`Precision`, `Recall`, `F1`),
  4. Normalization ablation comparison (`meaning_preserving` vs. `naive`),
  5. OCR error propagation ($\Delta\text{MAE}$ comparing `gt_text` vs. `ocr_prep` vs. `ocr_raw`) and paired Wilcoxon signed-rank tests.
* **Outputs:** `results/ai_eval_summary.csv`, `results/error_propagation.csv`, significance test CSVs, and figures.
* **Tests:** `tests/test_grader_eval.py` (exact `MAE`, `RMSE`, `Precision`/`Recall`/`F1`, $\Delta\text{MAE}$, and agreement metrics on synthetic fixtures).

---

## 3. Shared Team Task (Dataset Collection & Ground Truthing)

While coding starts right away using starter files and mock fixtures, all four members collaborate on the real benchmark dataset:
1. Collect anonymized cropped handwritten exam answer images in `data/raw_images/` (strip names and student IDs before saving).
2. Expand `data/questions_rubrics.json` with all exam questions, model answers, and weighted rubric concepts (`weights` summing to `1.0`).
3. Populate `data/annotations.csv` with `dev`/`test` splits, verified `gt_text`, two independent human grader scores (`human_score_1`, `human_score_2`), `human_score_norm`, and binary concept labels (`concept_labels_json`).
4. Verify dataset integrity before running final benchmarks:
   ```bash
   python3 -m src.common.io_schemas --check-images
   ```

---

## 4. Getting Started on Git

Each teammate pulls `dev` and creates their dedicated feature branch:

```bash
git checkout dev
git pull origin dev

# Replace <branch> with your assigned branch:
# feat/track1-ocr | feat/track2-ocr-eval | feat/track3-exam-grader | feat/track4-grader-eval
git checkout -b <branch>
```

Keep changes scoped to your own `src/<track>/` and `tests/test_<track>.py` files, validate contracts using `src/common/io_schemas.py`, and open a pull request back into `dev` when your tests pass.
