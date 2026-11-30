# Independent Workstreams & Contract Isolation Plan

This plan structures the project into **four independent technical workstreams** so work on **OCR**, **OCR evaluation**, **AI exam evaluation**, and **evaluation of the AI evaluation** can proceed in parallel without blocking one another.

---

## 1. The 4 Independent Tracks

| Track | Package | Core Responsibility | Depends On (Runtime Inputs) | Does NOT Depend On |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1: OCR Pipeline** | `src/ocr/` | Image preprocessing + running local OCR/HTR engines on raw & preprocessed images | `data/raw_images/`, `data/annotations.csv` (`sample_id`, `image_path`) | `ocr_eval`, `exam_grader`, `grader_eval` |
| **Track 2: Evaluation of the OCR** | `src/ocr_eval/` | Computing `CER`, `WER`, latency stats, `raw` vs. `preprocessed` Wilcoxon tests, and OCR defect logs | `data/annotations.csv` (`gt_text`), `results/ocr_outputs.csv` *(or mock fixture)* | `ocr` code, `exam_grader`, `grader_eval` |
| **Track 3: AI Evaluation of the Exam** | `src/exam_grader/` | Meaning-preserving text normalization, TF-IDF baseline, sentence-embedding scoring, weighted rubric concept matching | `data/questions_rubrics.json`, `data/annotations.csv` (`gt_text`), optional `results/ocr_outputs.csv` | `ocr` code, `ocr_eval`, `grader_eval` |
| **Track 4: Evaluation of the AI Evaluation** | `src/grader_eval/` | Human agreement, `MAE`/`RMSE`/`P`/`R`/`F1`, normalization ablation, OCR error propagation ($\Delta\text{MAE}$), significance tests | `data/annotations.csv` (human marks & concept labels), `results/ai_predictions.csv` *(or mock fixture)* | Internal code of `ocr`, `ocr_eval`, or `exam_grader` |

---

## 2. How Independence Is Enforced Technically

### 2.1 Zero Cross-Imports Between Track Packages
- `src/ocr/`, `src/ocr_eval/`, `src/exam_grader/`, and `src/grader_eval/` may only import from Python stdlib, third-party libraries, and `src/common/` (paths, seeds, schema validation).
- They **never import each other**. Integration happens purely through the agreed CSV/JSON contracts:
  - `results/ocr_outputs.csv` (produced by Track 1, read by Tracks 2 & 3)
  - `results/ai_predictions.csv` (produced by Track 3, read by Track 4)

### 2.2 Mock Fixtures for Day-1 Parallel Development
To prevent Track 2 and Track 4 from waiting on Track 1 and Track 3:
- `tests/fixtures/mock_ocr_outputs.csv` mimics Track 1's schema with ~10 realistic noisy/clean OCR strings so **Track 2 (`ocr_eval`)** can be coded, tested, and verified immediately.
- `tests/fixtures/mock_ai_predictions.csv` mimics Track 3's schema across `gt_text`, `ocr_prep`, and `ocr_raw` rows so **Track 4 (`grader_eval`)** can compute `MAE`, `Precision/Recall/F1`, $\Delta\text{MAE}$, and Wilcoxon tests immediately.
- **Track 3 (`exam_grader`)** defaults to scoring `gt_text` from `data/annotations.csv` when `--ocr` is omitted, so all NLP/scoring algorithms are built and calibrated independently before a single image is processed by OCR.

---

## 3. Standalone Execution & Integration Sequence

Each track exposes its own standalone CLI command and test file:

```bash
# Track 1: Run OCR (raw + preprocessed) -> produces results/ocr_outputs.csv
python -m src.ocr.run_ocr --annotations data/annotations.csv --out results/ocr_outputs.csv

# Track 2: Evaluate OCR independently -> produces results/ocr_eval_*.csv
python -m src.ocr_eval.run_ocr_eval --ocr results/ocr_outputs.csv --annotations data/annotations.csv --out-dir results/

# Track 3: Run AI exam evaluation on gt_text (and optionally ocr_outputs.csv) -> produces results/ai_predictions.csv
python -m src.exam_grader.run_grader --rubrics data/questions_rubrics.json --annotations data/annotations.csv --ocr results/ocr_outputs.csv --out results/ai_predictions.csv

# Track 4: Evaluate AI exam grading & error propagation -> produces results/ai_eval_*.csv
python -m src.grader_eval.run_grader_eval --predictions results/ai_predictions.csv --annotations data/annotations.csv --out-dir results/
```

Once all four tracks pass their independent `pytest` suites (`tests/test_ocr.py`, `tests/test_ocr_eval.py`, `tests/test_exam_grader.py`, `tests/test_grader_eval.py`), `experiments/run_all.py` simply invokes the four CLI stages end-to-end on the shared dataset.

---

## 4. Suggested Git Branching Off `dev`

1. Freeze `data/questions_rubrics.json`, `data/annotations.csv` schema, and `tests/fixtures/` directly on `dev` first.
2. Create four independent feature branches off `dev`:
   - `feat/track1-ocr` (`src/ocr/`, `tests/test_ocr.py`)
   - `feat/track2-ocr-eval` (`src/ocr_eval/`, `tests/test_ocr_eval.py`)
   - `feat/track3-exam-grader` (`src/exam_grader/`, `tests/test_exam_grader.py`)
   - `feat/track4-grader-eval` (`src/grader_eval/`, `tests/test_grader_eval.py`)
3. Merge each track back into `dev` via pull request once its standalone CLI and unit tests pass cleanly.
