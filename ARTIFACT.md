# FasterOmni Artifact Evaluation & Reproduction Guide

This guide covers CPU-only artifact verification and figure reproduction, plus GPU reproduction of the 1,322-question / 766-video benchmark suite.

---

## 1. Hardware & Software Environment

- **Reference GPU Host**: Single NVIDIA RTX 5090 (32 GB VRAM), Linux x86_64, CUDA 12.x, Python 3.10+.
- **Target Hardware** — Single-GPU workstations and local edge servers with 24–32 GB of VRAM and `bfloat16` support. On the 32 GB reference GPU, FasterOmni-Full peaks at 19.71 GiB allocated and 24.58 GiB reserved for Qwen.
- **Core Python Dependencies**: Pinned in [`requirements.txt`](requirements.txt) (`torch==2.10.0`, `transformers==5.3.0`, `av==16.1.0`, `qwen-omni-utils==0.0.9`, `librosa==0.11.0`, `numpy==2.2.6`, `PyYAML`, `matplotlib`, `pytest>=8`).
- **Base Models**. [`Qwen/Qwen2.5-Omni-7B`](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) uses VTW19 and [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5) uses VTW22. Both use `bf16` and deterministic greedy decoding with `seed=42`.

---

## 2. Fast Verification ("Kick the Tires", CPU-Only, < 30s)

Before downloading model weights or video datasets, verify the repository packaging, dual-threshold gating logic, manifest integrity, and self-contained paper figure reproduction:

```bash
./scripts/kick_the_tires.sh
```

What this script checks:
1. **`pytest -v`** checks exact dual-threshold routing, coverage monotonicity, encoder cache behavior, and packaging hygiene ([gating tests](tests/test_nfloor_gating.py), [smoke tests](tests/test_repo_smoke.py)).
2. **`scripts/demo.py --dry-run`**: Exercises container GOP parsing and gating dispatch without GPU weights.
3. **`python3 -m eval.verify_offline_766`**: Verifies the frozen 1,322-question / 766-video manifest counts and SHA256 provenance recorded in [`data/manifest_provenance.json`](data/manifest_provenance.json).
4. **`./scripts/reproduce_figures.sh`**: Regenerates all 7 paper figures (PDF + PNG) from the verified JSON/JSONL summaries under `results/` and runs automated layout checks.

---

## 3. Paper Claims-to-Artifact Mapping

| Paper Element | Artifact Input / Script | Command |
| :--- | :--- | :--- |
| **Table 1** (MVBench 500 motion-vector availability) | `analysis/codecsight_mv_audit/audit_motion_vectors.py` | `python3 analysis/codecsight_mv_audit/audit_motion_vectors.py --help` |
| **Table 2** (1,322-question main comparison) | `eval/runner.py` (`--suite main`), `results/MAIN_TABLE_1322.json` | `./scripts/eval_main_table.sh --data-root <DATA_ROOT>` |
| **Table 3** (MiniCPM-o 4.5 cross-architecture generalization, 1,322 questions) | `scripts/calibrate_vtw.py`, `eval/runner.py`, [verified results](results/MINICPMO45_GENERALIZATION_1322.json) | [MiniCPM-o 4.5 reproduction commands](README.md#minicpm-o-45-generalization) |
| **Fig. 1** (I-frame supply distribution across 766 videos) | `scripts/generate_verified_figures.py` | `./scripts/reproduce_figures.sh --output-dir outputs/figures` |
| **Fig. 3** (Baseline accuracy vs. speedup comparison) | `scripts/generate_verified_figures.py` | `./scripts/reproduce_figures.sh --output-dir outputs/figures` |
| **Fig. 4a / 4b** (MVBench gating fallback accuracy & frames) | `scripts/generate_verified_figures.py` | `./scripts/reproduce_figures.sh --output-dir outputs/figures` |
| **Fig. 5** (Video-MME $N_{\text{floor}}$ Pareto frontier) | `eval/runner.py` (`--suite pareto`), `results/PARETO_VIDEOMME.json` | `./scripts/eval_pareto_nfloor.sh --data-root <DATA_ROOT>` |
| **Fig. 6** (End-to-end stage breakdown and paired two-turn latency) | `scripts/generate_verified_figures.py`, [`results/FIG6_METRICS.json`](results/FIG6_METRICS.json) | `./scripts/reproduce_figures.sh --figure6-only --output-dir outputs/figures` |

Figure 6 counts overlapping host gaps and consumer waits once. It assigns FOCUS candidate decoding and BLIP scoring to auxiliary selection and attributes the remaining wall time outside GPU generation and host intervals to processor and prompt work.

All hyperparameters are declared explicitly in [`configs/`](configs/):
- [`configs/fasteromni_default.yaml`](configs/fasteromni_default.yaml): $N_{\min}=4$, $N_{\text{floor}}=24$, $K_{\max}=32$, `vtw_layers=19`, `input_reuse=true`, `async_prefetch=true`, `encoder_reuse=true`.
- [`configs/fasteromni_no_floor.yaml`](configs/fasteromni_no_floor.yaml): $N_{\text{floor}}=0$ high-speed ablation.
- [`configs/nfloor_sweep.yaml`](configs/nfloor_sweep.yaml): $N_{\text{floor}} \in \{0, 16, 18, 20, 24\}$.

---

## 4. Full GPU Benchmark Reproduction

### 4.1 Dataset Preparation

Due to dataset licensing, video files are not redistributed in this repository. Download the three public benchmarks and place them under a single `<DATA_ROOT>` directory matching the relative `video_path` entries in [`data/expanded_holdout.jsonl`](data/expanded_holdout.jsonl):

- **Video-MME** (518 questions / 259 videos, filtered to 30–180 s)
- **NExT-QA** (566 questions / 283 videos, filtered to 30–180 s)
- **MVBench** (238 questions / 224 videos, entire frozen cohort retained, including clips under 30 s, to evaluate keyframe scarcity and fallback)

You can validate media presence and offline GOP statistics against your local `<DATA_ROOT>` before launching GPU runs:

```bash
python3 -m eval.verify_offline_766 --data-root /path/to/datasets --receipt outputs/offline_766.json
```

### 4.2 Running Core & Baseline Arms

```bash
export FASTEROMNI_MODEL=/path/to/Qwen2.5-Omni-7B
export FASTEROMNI_MEDIA_ROOT=/path/to/datasets

# Small GPU smoke check (e.g., first 10 questions on Video-MME)
python3 -m eval.runner --suite main --arms qwen_uniform32 fasteromni_full_nf24 --dataset Video-MME --limit 10 --output-dir outputs/gpu_smoke

# Full 1,322-question FasterOmni & token-pruning comparison
./scripts/eval_main_table.sh --arms qwen_uniform32 fastv_k2_r50 omnizip_joint_audio fasteromni_off_nf24 fasteromni_full_nf24 fasteromni_full

# Full Video-MME N_floor sweep (518 questions)
./scripts/eval_pareto_nfloor.sh --arms fasteromni_full_nf0 fasteromni_full_nf16 fasteromni_full_nf18 fasteromni_full_nf20 fasteromni_full_nf24
```

### 4.3 Optional FOCUS (BLIP-ITM) Baseline Setup

Because the FOCUS scorer relies on a separate BLIP-ITM runtime (pinned SeViLA commit `419e7281da60169d98ca7e81dbce10c8d4019b6b` and AKS commit `b0b8a58fedf1d05d78151e2969cecde60e83721d`), FasterOmni runs it in an isolated subprocess to prevent dependency and VRAM conflicts:

1. Create a dedicated virtualenv using [`baselines/focus/requirements-scorer-linux.txt`](baselines/focus/requirements-scorer-linux.txt).
2. Point `FASTEROMNI_FOCUS_SOURCE_ROOT` to your checkout of the upstream FOCUS/SeViLA/AKS sources and populate a config JSON from [`baselines/focus/scorer_config.example.json`](baselines/focus/scorer_config.example.json).
3. Pass `--focus-config /path/to/scorer_config.json` to include FOCUS in the default suite. If you select `focus32` explicitly with `--arms`, the config is required.

---

## 5. Expected Outputs & Tolerances

- **MiniCPM-o 4.5**. With `openbmb/MiniCPM-o-4_5` and VTW22, FasterOmni-Full achieves **2.16×** overall and **2.70×** on Video-MME, with **77.00%** overall accuracy versus **77.76%** for Uniform-32. [Verified results](results/MINICPMO45_GENERALIZATION_1322.json)
- **Accuracy**: Deterministic greedy decoding (`seed=42`) yields exact agreement with [`results/MAIN_TABLE_1322.json`](results/MAIN_TABLE_1322.json) on the same PyTorch/CUDA/Transformers versions (up to ±0.15% across different GPU architectures due to `bf16` kernel reduction order).
- **Wall-Clock Speedup**: Reference RTX 5090 32 GB achieves **3.32×** overall (`2,108.4 s` vs. `6,990.3 s` for `Qwen2.5-Omni-7B`) and **4.04×** on Video-MME (`944.4 s` vs. `3,811.1 s`). Relative speedups may vary slightly with CPU core count, NVMe I/O bandwidth, and GPU generation while preserving the same qualitative ranking (`FasterOmni-Full > FasterOmni-Core > OmniZip ≈ FastV ≈ Qwen > FOCUS`).
- **Peak GPU Memory** — On the RTX 5090 (32 GB), `FasterOmni-Full` ($N_{\text{floor}}=24$) reduces Qwen's peak reserved VRAM from `30.05 GiB` to `24.58 GiB`, with `19.71 GiB` peak allocated.
