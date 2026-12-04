# FasterOmni

**Training-Free End-to-End Inference Acceleration for Omnimodal Video-Audio LLMs on Resource-Constrained Single-GPU Workstations**

FasterOmni accelerates `Qwen2.5-Omni-7B` end-to-end across video decoding, multimodal encoding, and LLM prefill/decoding without any retraining or model weight modification. Designed for 24–32 GB single-GPU workstations and local edge servers serving short-video multi-turn QA workloads (30–180s), FasterOmni combines:

1. **Zero-Decode Dual-Threshold I-Frame Supply Gating (§4.1–4.2)** — Inspects container-level GOP/keyframe metadata before decoding to route each video between Seek-first uniform I-frame sampling and standard sparse fallback, using lower safety gate $N_{\min}=4$ and temporal-coverage floor $N_{\text{floor}}=24$.
2. **Layer-19 Visual Token Withdrawal (`VTW19`, §4.3)** — Withdraws redundant visual tokens at decoder layer 19 (selected via frozen 25-question KL calibration, $\text{KL}=0.0024$) while preserving audio and text tokens.
3. **System-Level Pipeline Co-Design (§4.4)** — Combines cross-question multimodal encoding reuse (`EncoderCache`) with process-isolated asynchronous CPU media preparation (`PrefetchRingBuffer` via `spawn`/`Pipe`) to eliminate CPU-GPU serialization stalls.

<p align="center">
  <img src="assets/architecture.png" alt="FasterOmni Two-Stage Compression and System Pipeline" width="90%">
</p>

---

## Main Results (1,322 Questions / 766 Videos on RTX 5090 32 GB)

Evaluated on the frozen 30–180s holdout cohort (518 Video-MME + 566 NExT-QA + 238 MVBench; 1,190 audio-bearing questions; `seed=20261111`, up to 2 questions/video) using `Qwen2.5-Omni-7B` (`bf16`). All numbers are reproduced directly from [`results/MAIN_TABLE_1322.json`](results/MAIN_TABLE_1322.json) and [`results/PARETO_VIDEOMME.json`](results/PARETO_VIDEOMME.json).

| Method | Cohort | Accuracy | Wall Time | End-to-End Speedup | Peak VRAM (Alloc / Resv) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-Omni-7B` (32 frames) | 1,322 | 78.21% | 6,990.3 s | 1.00× | 22.18 / 30.05 GiB |
| `FastV` ($K=2, R=50\%$) | 1,322 | 78.21% | 6,651.3 s | 1.05× | 20.21 / 30.68 GiB |
| `FOCUS` (BLIP-ITM, 32-frame cap) | 1,322 | 77.38% | 11,273.8 s | 0.62× | 22.18 / 25.76 GiB |
| `OmniZip` (audio-bearing subset) | 1,190 | 78.49% | 6,309.7 s | 1.08×* | 19.53 / 29.85 GiB |
| `FasterOmni-off` ($N_{\text{floor}}=24$, no cache/prefetch) | 1,322 | 76.85% | 4,596.8 s | 1.52× | 19.51 / 27.29 GiB |
| **`FasterOmni-full` (Default, $N_{\min}=4, N_{\text{floor}}=24$)** | **1,322** | **76.85%** | **2,108.4 s** | **3.32×** | **19.71 / 24.58 GiB** |
| `FasterOmni-full` (High-speed, $N_{\text{floor}}=0$) | 1,322 | 76.10% | 1,864.5 s | 3.75× | 19.71 / 24.58 GiB |

> \* On the 1,190-question paired audio-bearing subset, `FasterOmni-full` ($N_{\text{floor}}=24$) achieves **77.73%** (925/1,190) at **3.61×** speedup vs. `OmniZip` **78.49%** (934/1,190) at **1.08×** (exact two-sided McNemar $p=0.380$). On the full 1,322-question cohort, `FasterOmni-full` ($N_{\text{floor}}=24$) vs. `Qwen2.5-Omni-7B` shows no statistically significant accuracy drop (two-sided McNemar / cluster-permutation $p=0.063$).

<p align="center">
  <img src="assets/pareto_videomme.png" alt="Video-MME N_floor Accuracy-Speedup Pareto Frontier" width="88%">
</p>

### Video-MME $N_{\text{floor}}$ Sweep (518 Questions)

| Configuration | $N_{\text{floor}}$ | Accuracy | Wall Time | Speedup vs. Qwen | Mean Input Frames |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fasteromni_full` | 0 | 73.36% (380/518) | 728.3 s | 5.23× | 13.62 |
| `fasteromni_full_nf16` | 16 | 74.32% (385/518) | 793.0 s | 4.81× | 17.05 |
| `fasteromni_full_nf18` | 18 | 74.52% (386/518) | 840.7 s | 4.53× | 18.22 |
| `fasteromni_full_nf20` | 20 | 73.75% (382/518) | 881.2 s | 4.32× | 19.28 |
| **`fasteromni_full_nf24`** | **24** | **75.68% (392/518)** | **944.4 s** | **4.04×** | **21.10** |

---

## Repository Structure

```text
FasterOmni/
├── fasteromni/                  # Core system package (§4.1–§4.4)
│   ├── pipeline.py              # End-to-end FasterOmniPipeline & dual-threshold gating
│   ├── encoder_cache.py         # Cross-question multimodal EncoderCache
│   ├── prefetch_buffer.py       # Process-isolated asynchronous PrefetchRingBuffer
│   ├── cpu_worker.py            # Spawn/Pipe CPU media worker
│   ├── cpu_prepare.py           # Model-free frame selection & media preparation
│   ├── time_alignment.py        # Video-audio temporal alignment
│   ├── token_manager.py         # Unified visual-token reduction dispatcher
│   ├── modules/                 # Zero-decode GOP parser & Seek-first I-frame decoder
│   └── token_plugins/           # VTW19, 25-question KL calibration, Qwen bridge
├── baselines/                   # Head-to-head comparison methods
│   ├── fastv/                   # FastV K=2 R=50% + upstream AST parity verifier
│   ├── focus/                   # FOCUS BLIP-ITM frame-selection subprocess adapter
│   ├── omnizip/                 # OmniZip joint audio-visual token compression
│   └── divprune/                # DivPrune max-min visual token selection
├── analysis/
│   └── codecsight_mv_audit/     # §3 Table 1: PyAV motion-vector availability audit (MVBench 500)
├── eval/                        # Unified GPU evaluation runner & 766-video offline verifier
├── configs/                     # Declarative paper hyperparameters (YAML)
├── data/                        # Frozen 1,322-question manifests & SHA256 provenance (no media)
├── results/                     # Verified summary JSONs & compact per-question records (< 1.2 MB)
├── scripts/                     # One-command demo, kick-the-tires, eval, and figure reproduction
├── assets/                      # Architecture and result figures
└── tests/                       # Unit, gating-regression, and packaging smoke tests
```

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For CPU-only verification, unit testing, and paper figure reproduction (no GPU or model weights required), install the package dependencies with `pip install -e ".[dev]"` (CPU-only PyTorch wheel works; `ffmpeg` CLI is used by the isolated-worker fixture test).

---

## Quick Start

### 1. Kick the Tires (CPU-only, ~15 seconds)

Runs the full unit & regression test suite (`17` tests / `575` subtests), dual-threshold gating dry-run demo, 1,322-question / 766-video manifest integrity verification, and regenerates all 7 paper figures directly from `results/`:

```bash
./scripts/kick_the_tires.sh
```

### 2. Inspect Dual-Threshold Gating on Any Video (CPU Dry-Run)

```bash
# Synthetic 30-GOP inspection
python3 scripts/demo.py --dry-run --gop-count 30 --n-min 4 --n-floor 24

# Real video file GOP inspection (no GPU needed)
python3 scripts/demo.py --dry-run --video /path/to/video.mp4
```

### 3. Single-Video Multi-Turn QA Inference (Single 24–32 GB GPU)

```bash
python3 scripts/demo.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --video /path/to/video.mp4 \
  --question "What is the speaker demonstrating?" \
  --question "What happens right after the transition?"
```

### 4. Reproduce Paper Figures & Benchmarks

```bash
# Regenerate all paper PDF/PNG figures from verified results/ (no GPU required)
./scripts/reproduce_figures.sh --output-dir outputs/figures

# Run 1,322-question main comparison on GPU
./scripts/eval_main_table.sh --data-root /path/to/datasets --model Qwen/Qwen2.5-Omni-7B

# Run Video-MME N_floor sweep (floors = 0, 16, 18, 20, 24) on GPU
./scripts/eval_pareto_nfloor.sh --data-root /path/to/datasets --model Qwen/Qwen2.5-Omni-7B
```

See [`ARTIFACT.md`](ARTIFACT.md) for detailed hardware/software prerequisites, dataset layout, FOCUS isolated scorer setup, and expected numerical tolerances.

## License

This project is released under the [MIT License](LICENSE).
