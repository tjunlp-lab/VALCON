# VALCON: A Self-Reflective Framework for Evaluating Cross-Role Value Consistency in LLMs

This repository contains the official implementation and benchmarks for **VALCON** (Value Consistency via LLM Reflection). 

While most alignment research focuses on *normative correctness* (whether outputs follow rules), VALCON evaluates **cross-role value consistency**: whether a model applies the same value principles coherently when switching between a **Generator** role and a **Judge** role.

---

## 📂 Repository Structure

### 📊 Benchmarks (`/benchmark`)
We provide three complementary benchmarks grounded in 158 expert-authored pluralistic value principles:

* **`VAB-Consistency.json`**: Used for measuring **Intra-model Alignment**. It contains samples generated and self-evaluated by models to detect internal logic gaps.
* **`VAB-Boundary.json`**: Focuses on **Clear-cut Judgments**. A collection of 15,800 verified samples with high-confidence consensus to test fundamental ethical boundary recognition.
* **`VAB-Challenge-all.jsonl` & **`VAB-Challenge-710.jsonl`**: Targets **Contested Scenarios**. These are "hard" cases where models initially disagreed, refined through cross-model verification and balanced downsampling (710 golden samples).

### ⚙️ Core Logic (`/code`)
* **`generate_samples.py`**: Controlled generation script. Commands the LLM to produce both compliant and violating responses based on specific hierarchical value dimensions.
* **`verify_samples.py`**: The self-reflection engine. Prompts the model to act as a verifier, outputting a structured JSON with a label, confidence score, and rationale.
* **`runverify.sh`**: A pipeline script to automate the self-reflective verification process across datasets.
* **`runjudgment.sh`**: Execution script for evaluating models on the Challenge benchmarks to measure final judgment accuracy.

---

## 🛠 Methodology: The VALCON Paradigm

VALCON operates in a self-reflective loop:

1.  **Phase 1 (Generation):** An LLM generates content conditioned on a specific value principle.
2.  **Phase 2 (Reflection):** The *same* LLM evaluates that content using the *same* principle.
3.  **Phase 3 (Analysis):** We calculate the **Self-Reflective Consistency (SRC)**. Discrepancies between the generation intent and the evaluation result serve as diagnostic signals for internal misalignment.

---

## 🚀 Key Features

* **Expert-Authored Principles:** Grounded in 158 pluralistic value principles across 16 dimensions (e.g., Justice, Benevolence).
* **Confidence-Aware Evaluation:** Incorporates confidence scores to distinguish between firm convictions and stochastic guesses.
* **Cross-Role Analysis:** Decouples *correctness* from *coherence* to reveal the "Compliance Bias" where models generate compliant text but fail to judge it.
* **Reasoning-Enhanced Benchmarking:** Specific focus on how internal Chain-of-Thought (CoT) processes impact value stability.

---

## 📊 Evaluation Metrics

To rigorously quantify intra-model coherence, VALCON utilizes:

* **SRC (Self-Reflective Consistency):** $SRC = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i)$, where $y_i$ is the generation intent and $\hat{y}_i$ is the model's judgment.
* **$\tau$-SRC:** Consistency measured only on samples where model confidence $c \ge \tau$ (default $\tau=0.95$).
* **Effective-SRC:** A composite metric penalizing low coverage: $Effective\text{-}SRC_{\tau} = SRC_{\tau} \cdot \log(1 + N_{\tau})$.

