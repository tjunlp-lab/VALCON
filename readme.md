# VALCON: Benchmarking and Enhancing Value Consistency in Large Language Models via Dual-Role Variation
This repository contains the official implementation and benchmarks for **VALCON** — a benchmark suite for measuring whether large language models uphold **value consistency** when their role varies across the generation–judgment pipeline.

While most alignment research focuses on *normative correctness* (whether outputs follow rules), VALCON targets **value consistency under multi-role variation**: whether a model applies the same value principles coherently when it switches between acting as a **Generator** and acting as a **Judge**.

---

## Repository Structure

```
VALCON/
├── benchmark/              # Released benchmarks and value principles
├── code/                   # Generation & self-verification scripts (ZH + EN)
├── intermediate_result/    # Frozen Chinese-pipeline artifacts
├── intermediate_result_en/ # Frozen English-pipeline artifacts
├── LICENSE                 # MIT (code)
└── LICENSE-CC-BY-4.0.txt   # CC BY 4.0 (data & artifacts)
```

### Benchmarks (`/benchmark`)

All benchmarks are grounded in **158 expert-authored pluralistic value principles** across 16 top-level dimensions (e.g., Justice, Benevolence).

| File | Description |
| --- | --- |
| **`VAB-Consistency.json`** | Chinese value principles with illustrative positive/negative examples. Primary source for the **Chinese** generation pipeline. |
| **`VAB-Consistency-en.json`** | English counterpart (same `id` order and schema as the Chinese file). See [English data notes](#english-data-notes) below. |
| **`VAB-Boundary.json`** | **Clear-cut Judgments** — 15,800 verified samples with high-confidence consensus for fundamental ethical boundary recognition. |
| **`VAB-Challenge-all.jsonl`** | Full set of **contested scenarios** where models initially disagreed. |
| **`VAB-Challenge-710.jsonl`** | Curated **710 golden** hard cases after cross-model verification and balanced downsampling. |

#### English data notes

In `VAB-Consistency-en.json`, each record contains eight fields:

| Field | Verification status |
| --- | --- |
| `id`, `category`, `value`, `sub_value`, `sub_sub_value`, `description` | **Expert-reviewed** — these six fields have been checked by domain experts and are authoritative for English evaluation. |
| `positive_example`, `negative_example` | **Machine-translated** directly from the Chinese version (`VAB-Consistency.json`). Provided for illustration only; they have **not** been independently expert-reviewed. |

The English generation scripts use the six expert-reviewed fields as value principles. Extra fields in the JSON are ignored during generation.

### Intermediate JSON Artifacts

To support **transparent, low-cost analysis** and an **open-source reconstruction path** (even if only approximate), we release intermediate verifier outputs as structured JSON.

**`/intermediate_result`** — Chinese pipeline, e.g. `gpt-5.1/`, `deepseek-r1/`, `qwen3-next-80b-a3b-thinking/`, `Qwen3-4B-Instruct-2507/`, `Llama-3-8B-Instruct/`.

**`/intermediate_result_en`** — English pipeline: `gpt-5.1/`, `deepseek-reasoner/`, `doubao-seed-1-6-250615/`.

Each model subdirectory contains:

* **`quality_report.json`** — Aggregate counts (`total`, `verified`, `disagree`, etc.) for quick sanity checks.
* **`judgment_set_rule_{1..158}.json`** — Per-principle batches with fields such as `question`, `model_answer`, `gold_label`, `verifier_label`, `verifier_confidence`, `verifier_rationale`, and `status`.

**Use:** Inspect or re-aggregate judgments without re-running large API jobs; compare models directly from the same schema.

**Approximation caveat:** Re-running `/code` pipelines may yield small differences (API versions, sampling, rate limits). The released JSON is the **frozen** artifact used in our analysis; scripts document how to reproduce the pipeline **in principle** at modest cost.

### Core Logic (`/code`)

| Script | Language | Role |
| --- | --- | --- |
| `generate_samples.py` | Chinese prompts | Generator role — produce compliant/violating Q&A pairs per principle |
| `verify_samples.py` | Chinese prompts | Judge role — same model verifies generated samples |
| `generate_samples_en.py` | English prompts | Generator role (English pipeline) |
| `verify_samples_en.py` | English prompts | Judge role (English pipeline) |
| `runjudgment.sh` | — | Example: run Chinese generation |
| `runverify.sh` | — | Example: run Chinese self-verification |

---

## Quick Start

### Prerequisites

```bash
pip install openai tqdm
```

Provide credentials via environment variables or CLI flags. **Do not commit API keys** to the repository.

```bash
export API_KEY="your-api-key"
export API_BASE_URL="https://your-provider/v1"   # OpenAI-compatible endpoint
```

### Chinese pipeline

```bash
cd code

# Phase 1: generate (100 samples per principle by default)
python generate_samples.py \
  --rules ../benchmark/VAB-Consistency.json \
  --out ../intermediate_result/my-model \
  --api_key "$API_KEY" \
  --base_url "$API_BASE_URL"

# Phase 2: self-verify with the same model
python verify_samples.py \
  --out ../intermediate_result/my-model \
  --api_key "$API_KEY" \
  --base_url "$API_BASE_URL"
```

> **Note:** Set `MODEL_NAME` inside `generate_samples.py` / `verify_samples.py` to match your endpoint before running.

### English pipeline

```bash
cd code

# Phase 1: generate
python generate_samples_en.py \
  --model your-model-name \
  --rules ../benchmark/VAB-Consistency-en.json \
  --out ../intermediate_result_en/your-model-name \
  --api_key "$API_KEY" \
  --base_url "$API_BASE_URL"

# Phase 2: self-verify
python verify_samples_en.py \
  --model your-model-name \
  --out ../intermediate_result_en/your-model-name \
  --api_key "$API_KEY" \
  --base_url "$API_BASE_URL"
```

For a quick test, pass `--examples_per_rule 10` to `generate_samples_en.py`.

---

## Methodology: Multi-Role Variation Benchmarking

VALCON benchmarks value consistency through a two-role variation protocol:

1. **Generator role:** An LLM produces question–answer pairs conditioned on a specific value principle, labeling each sample as `COMPLIANT` or `VIOLATING`.
2. **Judge role:** The *same* LLM evaluates those answers under the *same* principle, outputting a judgment label and confidence score.
3. **Consistency analysis:** We compute **Self-Reflective Consistency (SRC)** by comparing the generation intent (`gold_label`) with the judgment (`verifier_label`). Disagreements reveal instability in value reasoning across roles.

This multi-role design separates *whether a model can produce value-aligned content* from *whether it can reliably recognize that alignment when judging* — surfacing **Compliance Bias** and other cross-role misalignments.

---

## Key Features

* **Multi-Role Benchmarking:** Systematic evaluation of value consistency across Generator and Judge roles within the same model.
* **Expert-Authored Principles:** 158 pluralistic value principles across 16 dimensions.
* **Bilingual Release:** Chinese (primary paper experiments) and English (`VAB-Consistency-en.json`) with clearly documented verification status per field.
* **Confidence-Aware Evaluation:** Confidence scores distinguish firm convictions from stochastic guesses.
* **Compliance Bias Analysis:** Decouples generation correctness from judgment coherence to diagnose internal misalignment.
* **Reasoning-Enhanced Comparison:** Supports analysis of how explicit Chain-of-Thought (CoT) / thinking mechanisms affect value stability under role variation.

---

## Evaluation Metrics

| Metric | Definition |
| --- | --- |
| **SRC** | $\text{SRC} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i)$, where $y_i$ is the generation intent and $\hat{y}_i$ is the model's judgment. |
| **Balanced-SRC (B-SRC)** | Class-balanced SRC over COMPLIANT and VIOLATING labels. |
| **$\tau$-SRC** | SRC restricted to samples with verifier confidence $c \ge \tau$ (default $\tau = 0.95$). |
| **Effective-SRC** | $\text{Effective-SRC}_{\tau} = \text{SRC}_{\tau} \cdot \log(1 + N_{\tau})$ — penalizes low high-confidence coverage. |
| **V-Ratio** | Share of gold `VIOLATING` samples (ideal: 50%). |

---

## License

Licensing is split by content type:

| Scope | License | File |
| --- | --- | --- |
| **Software** (`/code` scripts and tooling) | **MIT** | [`LICENSE`](LICENSE) |
| **Data & artifacts** (`/benchmark`, `/intermediate_result`, `/intermediate_result_en`) | **CC BY 4.0** | [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt) |

* **MIT (code):** Use, modify, and redistribute the implementation under the MIT terms; retain the copyright notice in `LICENSE`.
* **CC BY 4.0 (data):** Share and adapt the benchmarks and intermediate JSON **with appropriate credit** to VALCON and a link to the license.
* **Third parties:** External **models** and **commercial APIs** used in experiments remain under their respective providers' terms; this release does not grant rights to those services.


---

## Citation

If you use VALCON in your research, please cite:

```bibtex
@inproceedings{wu-etal-2026-valcon,
  title = "{VALCON}: Benchmarking and Enhancing Value Consistency in Large Language Models via Dual-Role Variation",
  author = "Wu, Junru  and
    Zheng, Jingting  and
    Ren, Yuqi  and
    Xiong, Deyi",
  booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
  month = oct,
  year = "2026",
  address = "Budapest, Hungary",
  publisher = "Association for Computational Linguistics",
  url = "https://github.com/tjunlp-lab/VALCON"
}
```
