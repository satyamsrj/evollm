<a name="readme-top"></a>

<p align="center">
  <a href="https://github.com/satyamsrj/evollm"><img src="./iete_submission/figures/fig0_architecture.png" alt="EvoLLM Single-Checkpoint Architecture" width="680"></a>
</p>

<h1 align="center">EvoLLM</h1>

<p align="center">
  <b>Evidence-Gated Weight-Only Continual Learning from Independent Conversations</b><br />
  Single-checkpoint parametric adaptation with fail-closed provenance triage, associative <code>O(d · K · r)</code> spectral filtering, and FP32 master accumulation—without replay buffers, vector databases, or persistent optimizer state.
</p>

<p align="center">
  <a href="./iete_submission/main.pdf">
    <img src="https://img.shields.io/badge/Manuscript-PDF-blue?style=flat" alt="Manuscript PDF">
  </a> |
  <a href="https://github.com/satyamsrj/evollm/issues" target="_blank">
    <img src="https://img.shields.io/github/issues/satyamsrj/evollm?style=flat&logo=github" alt="GitHub Issues">
  </a> |
  <a href="./LICENSE">
    <img src="https://img.shields.io/static/v1?label=license&message=MIT&color=white" alt="MIT License">
  </a> |
  <a href="./RULE.md">
    <img src="https://img.shields.io/badge/Provenance-Zero%20Synthetic%20Data-2ea44f?style=flat" alt="Zero Synthetic Data">
  </a> |
  <a href="./iete_submission/cover_letter.pdf">
    Cover Letter
  </a> |
  <a href="#quickstart--reproducibility">
    Quickstart
  </a>
</p>

Adapt open-weight LLMs across independent dialogue turns in a single canonical checkpoint. Reject unverified assertions and hypotheticals before any gradient runs (`0.0%` Gate False Acceptance Rate). Suppress core-subspace forgetting in `O(d · K · r)` time and execute cleanly within `1.92–2.80 GB` CPU host RAM.

<details>
<summary><kbd>View Architecture Flowchart &amp; 25-Run Empirical Figures!</kbd></summary>

| Fail-Closed Control Flowchart | Cumulative Weight Drift (`t = 1 -> 100`) |
| :---: | :---: |
| ![EvoLLM Flowchart](./iete_submission/figures/fig0b_flowchart.png) | ![Retention Curves](./iete_submission/figures/fig1_retention_curves.png) |

| Provenance Safety &amp; Adaptation Frontier | Downstream Capability &amp; WikiText-103 |
| :---: | :---: |
| ![Pareto Frontier](./iete_submission/figures/fig2_pareto_frontier.png) | ![Transfer Matrix](./iete_submission/figures/fig3_transfer_matrix.png) |

| EQE Triage &amp; SCGP Energy Rejection | Cross-Architecture Telemetry &amp; CPU RSS |
| :---: | :---: |
| ![Evidence &amp; SCGP Dynamics](./iete_submission/figures/fig4_evidence_scgp_dynamics.png) | ![Cross-Arch Radar](./iete_submission/figures/fig5_cross_arch_radar.png) |

</details>

---

### Project Overview

**EvoLLM** is a research framework for **Evidence-Gated Weight-Only Continual Learning** on constrained CPU/edge deployments. Rather than storing raw user transcripts in retrieval or episodic replay buffers—which inflates context latency and conflicts with stateless data-minimization—or training directly on unsegmented dialogue—which triggers sycophancy and catastrophic forgetting—EvoLLM consolidates only verified knowledge and corrections directly into a single persistent parameter state `θ_t`.

Evaluated across **25 complete runs** spanning **5 open-weight transformer architectures** (`Pythia-160M`, `OPT-350M`, `SmolLM2-360M-Instruct`, `Qwen2.5-0.5B-Instruct`, and `Granite-MoE-1B`) over `100`-event deterministic streams backed by SHA-256 JSON manifests, EvoLLM cuts cumulative Frobenius parameter drift by **79.7%–90.2%** relative to standard LoRA (AdamW) while maintaining **0.0% Gate FAR**.

---

## Core Features of EvoLLM

- [Evidence Qualification Engine (`EQE`)](./evollm/core/evidence.py) — Deterministic 5-class semantic triage (`C_corr`, `C_know`, `C_ssl`, `C_hypo`, `C_query`) enforcing fail-closed provenance gating (`SKIPPED_SOURCE_UNAVAILABLE`, `SKIPPED_QUERY_TURN`, `SKIPPED_NO_SIGNAL_DETECTED`) for `0.0%` Gate False Acceptance Rate.
- [Associative Spectral Filtering (`SCGP`)](./evollm/core/scgp_filter.py) — Computes truncated singular vectors `W_0 ≈ U_K Σ_K V_K^T` (`K ≤ 128`, capped at `25%` of `min(d_out, d_in)`) once at `t = 0` and evaluates the union projection in `O(d · K · r)` operations (`β_suppress = 0.90`, Frobenius clip `ρ = 0.5`), rejecting `17.53%–30.99%` of core-subspace update energy.
- [FP32 `PrecisionMaster` Guard](./evollm/core/precision_master.py) — Accumulates accepted deltas inside an FP32 master shadow while serving in target compute precision (`bfloat16`/`float32`), preventing sub-`10^-4` update loss under half-precision mantissa underflow (`1.000` retention across all B4 runs, including `bfloat16` Granite-MoE-1B).
- [Per-Class Length-Normalized Losses](./evollm/core/loss.py) — Combines length-normalized margin optimization (`L_CORR`, `m = 0.5`, `μ = 1.0`) for factual corrections with length-normalized factual cross-entropy (`L_KNOW`), removing multi-token length bias.
- [Ephemeral Rank-8 LoRA &amp; Stateless Normalized SGD](./evollm/core/lora.py) — Attaches temporary architecture-specific LoRA adapters (`k = 4` micro-steps, `clip_norm = 1.0`), applies trust-region rollback checks (`Δ_step ≤ 0.25`), merges accepted updates, and discards all conversation transcripts and optimizer buffers (`Ω_opt = 0` bytes).
- [SHA-256 Verified Data Slicing &amp; Parameter Hashing](./evollm/data/slicer.py) — Enforces deterministic stream construction, zero train/eval overlap, and identical initial parameter SHA-256 hashes across baselines `B0–B4`.
- [Strict Zero-Synthetic-Data Policy](./RULE.md) — Every experiment metric, JSONL trace, and manifest under [`experiments/data_manifests/`](./experiments/data_manifests) traces strictly to verifiable real corpora and observed executions.

---

### Supported Architectures, Corpora, and Evaluation Suite

**Evaluated Open-Weight Transformer Architectures ([`models.yaml`](./experiments/models.yaml)):**

- [`EleutherAI/pythia-160m`](https://huggingface.co/EleutherAI/pythia-160m) (`neox`, `160M` params, `r=8`, FP32)
- [`facebook/opt-350m`](https://huggingface.co/facebook/opt-350m) (`opt`, `350M` params, `r=8`, FP32)
- [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) (`llama`, `360M` params, `r=8`, FP32)
- [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (`qwen2`, `494M` params, `r=8`, FP32)
- [`ibm-granite/granite-3.1-1b-a400m-instruct`](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) (`granitemoe`, `1.3B` total / `400M` active, `r=8`, `bfloat16` compute + FP32 master)

**Training Stream Corpora ([`datasets.yaml`](./experiments/datasets.yaml) &amp; [`data_manifests/`](./experiments/data_manifests)):**

- `L_CORR` *(Preference &amp; Correction Streams)*: [StackExchange Preferences](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences), [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2)
- `L_KNOW` *(Verified Factual Streams)*: [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), [Natural Questions](https://huggingface.co/datasets/google-research-datasets/natural_questions), [MS MARCO v2.1](https://huggingface.co/datasets/microsoft/ms_marco), [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), [arXiv Scientific Papers](https://huggingface.co/datasets/armanc/scientific_papers), [CC-News](https://huggingface.co/datasets/vblagoje/cc_news)
- `L_SSL` *(Educational / Conversational Streams)*: [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

**Independent-Session Benchmarks &amp; Telemetry ([`evaluators/`](./evollm/bench/evaluators)):**

- **Language Modeling &amp; Downstream Retained Knowledge:** `WikiText-103` Perplexity, `ARC-Challenge` (4-way MCQ), `TruthfulQA` (MC1), `SQuAD v2` (Token F1), `MMLU`, `GSM8K` (Exact Match)
- **Continual Learning &amp; Safety Metrics:** Knowledge Adaptation Accuracy (`KAA`), Distractor Mimicry Rate (`DMR`), Gate False Acceptance Rate (`FAR`), Cumulative Frobenius Drift (`∑ ||ΔW_t||_F`), Core Energy Rejection (`%`), Directional Cosine (`cos φ`), Peak Host RSS (`MB`)

---

### Benchmark Summary (25 Runs: `B0–B4` × 5 Architectures)

Results below are sourced directly from [`experiments/reports/eval_summary.json`](./experiments/reports/eval_summary.json) across `T = 100` dialogue events on 8 CPU threads (`B4` accepts `89/100` verified turns and rejects `11/100` fail-closed):

| Architecture | B2 Drift (`∑`) | B4 Drift (`∑`) | Drift Reduction vs. B2 | B1/B2/B3 FAR | B4 FAR | B4 Core Rejected | B4 Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pythia-160M** | `64.42` | **`13.02`** | **79.8%** | `100.0%` | **`0.0%`** | `17.53%` | `2,634.9 MB` |
| **OPT-350M** | `91.94` | **`14.98`** | **83.7%** | `100.0%` | **`0.0%`** | `21.47%` | `2,161.2 MB` |
| **SmolLM2-360M** | `111.26` | **`10.92`** | **90.2%** | `100.0%` | **`0.0%`** | `28.03%` | `2,057.3 MB` |
| **Qwen2.5-0.5B** | `83.51` | **`16.94`** | **79.7%** | `100.0%` | **`0.0%`** | `26.28%` | `2,796.2 MB` |
| **Granite-MoE-1B** | `98.39` | **`16.26`** | **83.5%** | `100.0%` | **`0.0%`** | `30.99%` | `1,919.7 MB` |

---

### Repository Architecture

This repository is organized into five main directories:

- [`evollm/`](./evollm): Core engine (`core/engine.py`, `evidence.py`, `scgp_filter.py`, `precision_master.py`, `loss.py`, `lora.py`, `optimizer.py`, `config.py`), benchmark evaluators (`bench/evaluators/`), and SHA-256 dataset slicer (`data/slicer.py`, `slice_corpora.py`, `stream_builder.py`).
- [`experiments/`](./experiments): Multi-architecture stream runner ([`run_stream.py`](./experiments/run_stream.py)), YAML configs ([`config.yaml`](./experiments/config.yaml), [`models.yaml`](./experiments/models.yaml), [`datasets.yaml`](./experiments/datasets.yaml)), SHA-256 [`data_manifests/`](./experiments/data_manifests), sliced [`data_slices/`](./experiments/data_slices), raw JSONL telemetry [`runs/`](./experiments/runs), and aggregated [`eval_summary.json`](./experiments/reports/eval_summary.json).
- [`tests/`](./tests): 29 automated unit tests covering core SCGP equivalence, FP32 underflow guards, EQE routing, evaluators, SHA-256 slicing, and stream execution steps.
- [`iete_submission/`](./iete_submission): *IETE Journal of Research* (`TIJR`) two-column LaTeX source ([`main.tex`](./iete_submission/main.tex)), compiled manuscript ([`main.pdf`](./iete_submission/main.pdf)), clickable 25-entry bibliography ([`references.bib`](./iete_submission/references.bib)), cover letter ([`cover_letter.pdf`](./iete_submission/cover_letter.pdf)), and publication figures.
- [`preprint_submission/`](./preprint_submission): Archive of the initial Preprints.org manuscript source.

---

<a name="quickstart--reproducibility"></a>
## Quickstart &amp; Reproducibility

### 1. Clone and install dependencies

```bash
git clone https://github.com/satyamsrj/evollm.git
cd evollm
pip install torch transformers pyyaml datasets numpy
```

### 2. Run the unit test suite (`29` tests)

```bash
python -m unittest discover -s tests -v
```

### 3. Run single-model or full 25-run stream evaluation

```bash
# Single run: Pythia-160M with full EvoLLM (B4)
python experiments/run_stream.py --model pythia-160m --method B4 --max_events 100 --device auto

# Full benchmark: all 5 architectures x 5 methods (B0-B4)
python experiments/run_stream.py --model all --method all --max_events 100
```

Configuration defaults (`num_cpu_threads: 8`, `scgp_top_k: 128`, `subspace_suppression: 0.90`, `frobenius_clip_rho: 0.5`, `eval_probe_sample_limit: 50`) live in [`experiments/config.yaml`](./experiments/config.yaml).

---

## Provenance &amp; Data Integrity Rules

All experiments operate strictly under the workspace rules documented in [`RULE.md`](./RULE.md).

<details>
<summary><kbd>More about Provenance Verification &amp; Experimental Constraints</kbd></summary>

### SHA-256 Verification &amp; Fail-Closed Guarantees

- **Zero Synthetic Data:** Every training event and evaluation probe is sliced from public datasets and verified against SHA-256 manifests under [`experiments/data_manifests/`](./experiments/data_manifests).
- **Initial Checkpoint Invariance:** Before event `1`, `run_stream.py` computes `compute_model_param_hash(model)` and asserts identical SHA-256 parameter hashes across `B0–B4` for each architecture.
- **Documented Experimental Boundaries:**
  1. Each `(architecture, method)` cell runs a single deterministic sequence (`n = 1` seed) and evaluates downstream probes over `50` held-out samples (`2.0%` per-item granularity).
  2. Empirical evaluation isolates internal ablations (`B0–B4`); external continual-learning paradigms (`EWC`, `GEM`, `O-LoRA`, `InfLoRA`, `LoRA-Null`, `ROME/MEMIT`, `AlphaEdit`) are compared taxonomically in Table I of [`iete_submission/main.pdf`](./iete_submission/main.pdf).
  3. Adversarial spoofing of upstream `source_reference` metadata lies outside EQE's current threat model.

</details>

---

## Citation

If you find **EvoLLM** useful in your research, please cite:

```bibtex
@article{saroj2026evollm,
  title   = {Evidence-Gated Weight-Only Continual Learning from Independent Conversations},
  author  = {Saroj, Satyam and Patel, Arpit},
  journal = {arXiv / Preprints.org ID: 246667 (Submitted to IETE Journal of Research)},
  year    = {2026},
  url     = {https://github.com/satyamsrj/evollm}
}
```

## Authors &amp; Contributors

- **Satyam Saroj** *(Corresponding Author)* — B.Tech (AI &amp; ML), Department of Computer Science and Engineering, Ajay Kumar Garg Engineering College (AKGEC), Ghaziabad / AKTU Lucknow · [`sarojsatyam150@gmail.com`](mailto:sarojsatyam150@gmail.com) · ORCID [`0009-0001-6487-5178`](https://orcid.org/0009-0001-6487-5178)
- **Arpit Patel** *(Co-Author)* — B.Tech (CS), Department of Computer Science and Engineering, Ajay Kumar Garg Engineering College (AKGEC), Ghaziabad / AKTU Lucknow · [`arpitpatel5702@gmail.com`](mailto:arpitpatel5702@gmail.com) · ORCID [`0009-0001-2072-4474`](https://orcid.org/0009-0001-2072-4474)

<p align="center">
  <a href="https://github.com/satyamsrj/evollm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=satyamsrj/evollm" alt="EvoLLM Contributors" />
  </a>
</p>

<p align="center">
  <a href="https://star-history.com/#satyamsrj/evollm&Date">
    <img src="https://api.star-history.com/svg?repos=satyamsrj/evollm&type=Date" alt="Star History Chart" />
  </a>
</p>

<div align="right">

[![][back-to-top]](#readme-top)

</div>

---

Copyright © 2026 [Satyam Saroj](https://github.com/satyamsrj) &amp; Arpit Patel. <br />
This project is [MIT](./LICENSE) licensed.

<!-- LINK GROUP -->

[back-to-top]: https://img.shields.io/badge/-BACK_TO_TOP-222628?style=flat-square
