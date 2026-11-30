# Experiments, Hypotheses & Evaluation Metrics Plan

This document specifies the experiments and quantitative metrics across the two independent evaluation tracks—**Track 2 (OCR Evaluation)** and **Track 4 (Evaluation of AI Exam Grading & Error Propagation)**—running against outputs produced by **Track 1 (OCR)** and **Track 3 (AI Exam Grader)**.

---

## 1. Objectives & Hypotheses Mapped to Tracks

| Objective | Owning Track | Testable Hypothesis |
| :--- | :--- | :--- |
| **SO1:** Handwriting OCR (Raw vs. Preprocessed) | Track 1 (data) + Track 2 (eval) | **H1:** Deterministic OpenCV preprocessing reduces mean CER and WER compared to raw images across pretrained OCR engines. |
| **SO2:** Meaning-Preserving Text Standardization | Track 3 (impl) + Track 4 (eval) | **H2:** Preserving negations, numbers, and domain terms prevents false high scores on `incorrect_negated` answers compared to naive stopword removal. |
| **SO3:** Lexical Similarity Baseline | Track 3 (impl) + Track 4 (eval) | **Baseline:** TF-IDF + cosine similarity captures literal lexical overlap but struggles on `correct_paraphrase` answers. |
| **SO4:** Semantic Similarity | Track 3 (impl) + Track 4 (eval) | **H3:** Pretrained sentence embeddings achieve significantly lower MAE than TF-IDF on `correct_paraphrase` responses. |
| **SO5:** Rubric & Concept Matching | Track 3 (impl) + Track 4 (eval) | **H4:** Combining semantic similarity with weighted rubric-concept matching reduces MAE over semantic scoring alone while yielding verifiable concept `Precision`, `Recall`, and `F1`. |
| **SO6:** Human Agreement & Error Propagation | Track 4 (eval) | **H5:** Raw OCR errors measurably degrade scoring MAE ($\Delta\text{MAE} > 0$) compared to verified transcriptions; preprocessing and rubric checking mitigate part of that degradation. |

---

## 2. Track 2 Metrics: Evaluation of the OCR Part (`src/ocr_eval/`)

Evaluated strictly on `results/ocr_outputs.csv` vs. `gt_text` in `data/annotations.csv` (independent of any grading logic):

### 2.1 Character & Word Error Rate (`SO1`)
For every sample $i$, engine $e$, and condition $c \in \{\text{raw}, \text{preprocessed}\}$:

$$\text{CER}_{i,e,c} = \frac{S_c + D_c + I_c}{N_c}, \qquad \text{WER}_{i,e,c} = \frac{S_w + D_w + I_w}{N_w}$$

where $S, D, I$ are character ($c$) or word ($w$) substitutions, deletions, and insertions against reference length $N$.

### 2.2 OCR Evaluation Experiment Table
* **Factors:** Engine (`Tesseract`, `EasyOCR`, `PaddleOCR`, `TrOCR`) $\times$ Condition (`raw` vs. `preprocessed`).
* **Metrics Reported:** Mean $\pm$ SD and Median (IQR) of `CER` and `WER`, mean `latency_ms`, empty-output count, and paired Wilcoxon signed-rank $p$-value comparing `raw` vs. `preprocessed` per engine.
* **OCR Defect Breakdown:** Counts of negation drops (`not`/`no`/`never` missing or altered), numeric corruptions, split/merged words, and skipped lines.

---

## 3. Track 4 Metrics: Evaluation of the AI Evaluation Part (`src/grader_eval/`)

Evaluated strictly on `results/ai_predictions.csv` vs. `data/annotations.csv` (`split == "test"`, independent of OCR implementation code):

### 3.1 Inter-Annotator Human Baseline
Measured on `data/annotations.csv` before evaluating any model:
* **Human-Human Score Agreement:** `MAE(human_score_1, human_score_2)` normalized to `[0, 1]`, plus Pearson $r$ and Spearman $\rho$.
* **Human-Human Concept Agreement:** Cohen's $\kappa$ across binary rubric-concept annotations.

### 3.2 Scoring Agreement (`SO3`, `SO4`, `SO5`)
Compare predicted score $\hat{s}_i \in [0, 1]$ against consensus `human_score_norm` $s_i^{\text{human}} \in [0, 1]$:

$$\text{MAE} = \frac{1}{M} \sum_{i=1}^{M} \left| \hat{s}_i - s_i^{\text{human}} \right|, \qquad \text{RMSE} = \sqrt{\frac{1}{M} \sum_{i=1}^{M} \left( \hat{s}_i - s_i^{\text{human}} \right)^2}$$

Also report Spearman rank correlation $\rho$ and stratified MAE across `answer_category` (`correct_literal`, `correct_paraphrase`, `partial`, `incorrect_negated`).

### 3.3 Rubric Concept Detection (`SO5`)
Across all test `(sample_id, concept_id)` pairs:

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 3.4 Normalization Ablation (`SO2`)
Evaluate `norm_mode == "naive"` vs. `norm_mode == "meaning_preserving"` on `gt_text` and `ocr_prep`, highlighting error differences on `incorrect_negated` responses.

### 3.5 OCR Error Propagation Analysis (`SO6`)
For every scoring method $m \in \{\text{Lexical}, \text{Semantic-Only}, \text{Semantic+Rubric}\}$ evaluated on the exact same `split == "test"` items:

$$\Delta\text{MAE}_m^{(\text{prep})} = \text{MAE}_m(\text{ocr\_prep}) - \text{MAE}_m(\text{gt\_text})$$

$$\Delta\text{MAE}_m^{(\text{raw})} = \text{MAE}_m(\text{ocr\_raw}) - \text{MAE}_m(\text{gt\_text})$$

| Scoring Method | Verified Text (`gt_text`) MAE | Preprocessed OCR (`ocr_prep`) MAE | Raw OCR (`ocr_raw`) MAE | $\Delta\text{MAE}^{(\text{prep})}$ | $\Delta\text{MAE}^{(\text{raw})}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Lexical Baseline (TF-IDF) | — | — | — | — | — |
| Semantic Similarity Only | — | — | — | — | — |
| Semantic + Rubric Matching | — | — | — | — | — |

---

## 4. Statistical Significance & Error Taxonomy

1. **Paired Significance Tests (Wilcoxon Signed-Rank, $\alpha = 0.05$):**
   - *Track 2:* `CER(raw)` vs. `CER(preprocessed)` and `WER(raw)` vs. `WER(preprocessed)` for each OCR engine.
   - *Track 4:* `|err(TF-IDF)|` vs. `|err(Semantic)|` (overall and `correct_paraphrase`), `|err(Semantic)|` vs. `|err(Semantic+Rubric)|`, and `|err(gt_text)|` vs. `|err(ocr_prep)|`.
2. **Qualitative Error Taxonomy (Track 2 + Track 4):**
   Document 8–12 concrete failure examples tracing how OCR errors propagate into grading errors:
   - **Negation Drop / Corruption:** e.g., `"not stored"` $\rightarrow$ `"stored"` causing false concept detection.
   - **Domain Keyword Distortion:** e.g., technical terms split or substituted, breaking TF-IDF while partially recoverable by embeddings.
   - **Numeric / Symbol Misread:** e.g., exponents, complexity bounds, or units corrupted.
   - **Line-Break / Spatial Skip:** missing lines lowering concept `Recall` and final mark.
   - **Semantic High / Factual Swap:** correct keywords in wrong causal relation causing false positives for semantic-only scoring.
