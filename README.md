<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner_light.png">
  <img alt="FasterOmni" src="assets/banner_light.png" width="720">
</picture>

<p>
  <a href="https://arxiv.org/abs/2612.46762"><img src="https://img.shields.io/badge/arXiv-2612.46762-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2612.46762"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-111111?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3F3F46?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.10-F0441A?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.10">
  <img src="https://img.shields.io/badge/Backbones-Qwen2.5--Omni--7B%20%7C%20MiniCPM--o%204.5-111111?style=flat-square" alt="Qwen2.5-Omni-7B and MiniCPM-o 4.5">
  <img src="https://img.shields.io/badge/Speedup-3.32%C3%97%20End--to--End-F0441A?style=flat-square" alt="3.32x Speedup">
  <img src="https://img.shields.io/badge/Peak%20VRAM-24.58%20GiB-3F3F46?style=flat-square" alt="24.58 GiB Peak VRAM">
</p>

<p>
  <strong>
    <a href="https://arxiv.org/abs/2612.46762">Paper</a> &nbsp;·&nbsp;
    <a href="#-highlights">Highlights</a> &nbsp;·&nbsp;
    <a href="#-architecture">Architecture</a> &nbsp;·&nbsp;
    <a href="#-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
    <a href="#-quick-start">Quick Start</a> &nbsp;·&nbsp;
    <a href="ARTIFACT.md">Artifact Guide</a> &nbsp;·&nbsp;
    <a href="#-citation">Citation</a>
  </strong>
</p>

</div>

<p align="center">
  <strong>FasterOmni</strong> is a training-free, end-to-end inference acceleration system for omnimodal video-audio LLMs (<code>Qwen2.5-Omni-7B</code>, <code>MiniCPM-o 4.5</code>) on <strong>resource-constrained single-GPU workstations and local edge servers (24–32 GB VRAM)</strong>. By co-designing zero-decode codec gating, late-layer visual token withdrawal, cross-question encoding reuse, and process-isolated asynchronous prefetching, FasterOmni speeds up end-to-end inference by <strong>3.32×</strong> on Qwen and <strong>2.16×</strong> on MiniCPM-o. Peak reserved VRAM drops by <strong>5.47 GiB</strong> on Qwen.
</p>

---

## ✨ Highlights

| **3.32× End-to-End Speedup** | **−5.47 GiB Peak Reserved VRAM** | **Zero Retraining** | **No Significant Accuracy Drop** |
| :---: | :---: | :---: | :---: |
| `2,108.4 s` vs. `6,990.3 s` across 1,322 questions (up to `4.04×` on Video-MME) | `19.71 GiB` allocated / `24.58 GiB` reserved on an RTX 5090 (32 GB), down from `30.05 GiB` reserved | Pure plug-and-play inference pipeline; zero fine-tuning or weight edits | `76.85%` vs. `78.21%` baseline (cluster-permutation / McNemar $p = 0.063$) |

- **Zero-Decode Dual-Threshold I-Frame Supply Gating (§4.1–4.2)** — Probes container-level GOP/keyframe tables *before* decoding. Videos with insufficient keyframe supply ($K_{\text{base}} < N_{\min}=4$, e.g., single-GOP clips) fall back cleanly to uniform sparse decoding, while mid-sparse videos ($7 \le M_{\text{valid}} < 48$) receive a temporal-coverage floor ($N_{\text{floor}}=24$) via Seek-first I-frame extraction.
- **Layer-19 Visual Token Withdrawal (`VTW19`, §4.3)** — Withdraws redundant visual tokens at decoder layer 19 (selected via frozen 25-question KL calibration, $\text{KL}=0.0024$) while keeping audio and text tokens intact.
- **Pipeline-Level CPU–GPU Co-Design (§4.4)** — Combines cross-question multimodal encoding reuse (`EncoderCache`) with a `spawn`/`Pipe` process-isolated asynchronous media buffer (`PrefetchRingBuffer`), eliminating CPU decode stalls and GIL contention during multi-turn QA.
- **Full Artifact & Figure Reproducibility** — Ships with frozen 1,322-question manifests, verified JSON summaries, head-to-head baselines (`FastV`, `FOCUS`, `OmniZip`, `DivPrune`), and one-command CPU-only verification (`./scripts/kick_the_tires.sh`).

---

## 🏗 Architecture

<div align="center">
  <img src="assets/architecture.png" alt="FasterOmni Two-Stage Compression and System Pipeline" width="92%">
  <p><em>Overview of FasterOmni's zero-decode dual-threshold I-frame gating, Layer-19 visual token withdrawal (VTW19), EncoderCache, and process-isolated PrefetchRingBuffer.</em></p>
</div>

| Stage | Component | Role in End-to-End Pipeline |
| :--- | :--- | :--- |
| **Stage 1 · Input** | `fasteromni/modules/gop_parser.py` & `frame_decoder.py` | Zero-decode GOP scan ($M_{\text{valid}}$) → dual-threshold gate ($N_{\min}=4, N_{\text{floor}}=24$) → Seek-first uniform I-frame decode or sparse fallback |
| **Stage 2 · Decoder** | `fasteromni/token_plugins/vtw.py` & `token_manager.py` | Drops visual tokens after LLM decoder layer 19 (`VTW19`), preserving full audio & text context |
| **Stage 3 · System** | `fasteromni/encoder_cache.py` & `prefetch_buffer.py` | Reuses visual/audio encoder outputs across multi-turn questions (`EncoderCache`) while overlapping CPU decode in isolated worker processes (`PrefetchRingBuffer`) |

---

## 📊 Benchmarks

We evaluated `Qwen2.5-Omni-7B` (`bf16`, deterministic greedy decoding) on a single **NVIDIA RTX 5090 (32 GB)** using the frozen cohort of **1,322 questions across 766 videos**. The 30–180 s filter applies to Video-MME (518 questions / 259 videos) and NExT-QA (566 questions / 283 videos). The full frozen MVBench cohort (238 questions / 224 videos) preserves short clips for evaluating keyframe scarcity and fallback behavior. The cohort includes 1,190 audio-bearing questions and uses `seed=20261111` with up to two questions per video. See [`results/MAIN_TABLE_1322.json`](results/MAIN_TABLE_1322.json) and [`results/PARETO_VIDEOMME.json`](results/PARETO_VIDEOMME.json).

**FasterOmni-Core** applies dual-threshold gating, seek-first I-frame decoding when applicable, and VTW19 independently for each query. **FasterOmni-Full** adds prepared-input reuse, asynchronous prefetch of the next video, and `EncoderCache` for follow-up queries. At the default floor, the result files identify these configurations as `fasteromni_off_nf24` and `fasteromni_full_nf24`, respectively.

| Method | Cohort | Accuracy | Wall Time | End-to-End Speedup | Peak VRAM (Alloc / Resv) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-Omni-7B` (32 frames) | 1,322 | 78.21% | 6,990.3 s | 1.00× | 22.18 / 30.05 GiB |
| `FastV` ($K=2, R=50\%$) | 1,322 | 78.21% | 6,651.3 s | 1.05× | 20.21 / 30.68 GiB |
| `FOCUS` (BLIP-ITM, 32-frame cap) | 1,322 | 77.38% | 11,273.8 s | 0.62× | 22.18 / 25.76 GiB |
| `OmniZip` (audio-bearing subset) | 1,190 | 78.49% | 6,309.7 s | 1.08×\* | 19.53 / 29.85 GiB |
| `FasterOmni-Core` ($N_{\text{floor}}=24$) | 1,322 | 76.85% | 4,596.8 s | 1.52× | 19.51 / 27.29 GiB |
| **`FasterOmni-Full` (Default, $N_{\min}=4, N_{\text{floor}}=24$)** | **1,322** | **76.85%** | **2,108.4 s** | **3.32×** | **19.71 / 24.58 GiB** |
| `FasterOmni-Full` (High-speed, $N_{\text{floor}}=0$) | 1,322 | 76.10% | 1,864.5 s | 3.75× | 19.71 / 24.58 GiB |

> \* On the 1,190-question paired audio-bearing subset, `FasterOmni-Full` ($N_{\text{floor}}=24$) reaches **77.73%** (`925/1,190`) at **3.61×** speedup vs. `OmniZip` **78.49%** (`934/1,190`) at **1.08×** (exact two-sided McNemar $p=0.380$). Across datasets, `FasterOmni-Full` ($N_{\text{floor}}=24$) achieves **4.04×** on Video-MME (`75.68%`), **3.26×** on NExT-QA (`82.16%`), and **1.95×** on MVBench (`66.81%`).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/baseline_comparison.png" alt="Main Baseline Comparison" width="100%">
      <br><sub><b>Fig. 3 ·</b> End-to-end accuracy vs. wall-clock speedup across all baselines.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/pareto_videomme.png" alt="Video-MME N_floor Pareto Frontier" width="100%">
      <br><sub><b>Fig. 5 ·</b> Accuracy–speedup Pareto frontier over <i>N</i><sub>floor</sub> on Video-MME (518 Qs).</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>View full Video-MME <i>N</i><sub>floor</sub> sweep table (518 questions)</b></summary>

<br>

| Configuration | $N_{\text{floor}}$ | Accuracy | Wall Time | Speedup vs. Qwen | Mean Input Frames |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fasteromni_full` | 0 | 73.36% (380/518) | 728.3 s | 5.23× | 13.62 |
| `fasteromni_full_nf16` | 16 | 74.32% (385/518) | 793.0 s | 4.81× | 17.05 |
| `fasteromni_full_nf18` | 18 | 74.52% (386/518) | 840.7 s | 4.53× | 18.22 |
| `fasteromni_full_nf20` | 20 | 73.75% (382/518) | 881.2 s | 4.32× | 19.28 |
| **`fasteromni_full_nf24`** | **24** | **75.68% (392/518)** | **944.4 s** | **4.04×** | **21.10** |

</details>

### Cross-Architecture Generalization (MiniCPM-o 4.5, 9B)

On the same 1,322 questions and RTX 5090, FasterOmni transfers the gate thresholds unchanged. The disjoint 25-question calibration cohort selects VTW after 22 of 36 decoder layers.

| Method | Video-MME | NExT-QA | MVBench | Overall | Wall Time | Speedup | Peak VRAM (Alloc / Resv) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform-32 | 81.66% | 81.98% | 59.24% | 77.76% | 7,631.95 s | 1.00× | 19.84 / 24.39 GiB |
| Uniform Matched-K | 81.85% | 82.51% | 59.66% | 78.14% | 6,093.67 s | 1.25× | 19.84 / 26.08 GiB |
| Gate + Seek-first | 80.31% | 80.92% | 59.24% | 76.78% | 5,726.57 s | 1.33× | 19.84 / 26.08 GiB |
| FasterOmni-Core (VTW22) | 80.69% | 80.92% | 59.66% | 77.00% | 5,755.01 s | 1.33× | 19.84 / 26.09 GiB |
| **FasterOmni-Full (VTW22)** | **80.69%** | **80.92%** | **59.66%** | **77.00%** | **3,540.34 s** | **2.16×** | **19.84 / 20.48 GiB** |

Full is **2.70×** faster on Video-MME and **2.95×** faster on the second query across 556 paired videos relative to Uniform-32. Peak allocated VRAM is about 19.84 GiB across arms. Against Uniform-32, Full has exact two-sided McNemar $p=0.295$ and exact video-cluster sign-flip $p=0.296$. Core and Full produce identical token IDs for all 1,322 questions. [Verified results and audio-subset metrics](results/MINICPMO45_GENERALIZATION_1322.json)

---

## 🚀 Quick Start

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> For CPU-only verification, unit testing, and paper figure reproduction (no GPU or model weights required), `pip install -e ".[dev]"` with a CPU PyTorch wheel + system `ffmpeg` CLI is sufficient.

### 1. Kick the Tires (CPU-Only, ~15s)

Runs the unit and regression tests, a dual-threshold gating dry run, and manifest integrity checks for all 1,322 questions across 766 videos. It also regenerates all 7 paper figures from `results/`.

```bash
./scripts/kick_the_tires.sh
```

### 2. Inspect Dual-Threshold Gating on Any Video (CPU Dry-Run)

```bash
# Synthetic 30-GOP routing check
python3 scripts/demo.py --dry-run --gop-count 30 --n-min 4 --n-floor 24

# Inspect a real MP4/MKV container without GPU
python3 scripts/demo.py --dry-run --video /path/to/video.mp4
```

### 3. Single-Video Multi-Turn QA Inference (24–32 GB GPU)

```bash
python3 scripts/demo.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --video /path/to/video.mp4 \
  --question "What is the speaker demonstrating?" \
  --question "What happens right after the transition?"
```

### 4. Reproduce Figures & Benchmarks

```bash
# Regenerate all 7 paper figures (PDF + PNG) from verified results/ (no GPU needed)
./scripts/reproduce_figures.sh --output-dir outputs/figures

# Run 1,322-question main comparison on GPU
./scripts/eval_main_table.sh --data-root /path/to/datasets --model Qwen/Qwen2.5-Omni-7B

# Run Video-MME N_floor sweep (0, 16, 18, 20, 24) on GPU
./scripts/eval_pareto_nfloor.sh --data-root /path/to/datasets --model Qwen/Qwen2.5-Omni-7B
```

Both benchmark commands run the external FOCUS baseline when you provide the optional `--focus-config` argument. For dataset preparation, FOCUS scorer setup, and expected tolerances across GPUs, see [**ARTIFACT.md**](ARTIFACT.md).

---

### MiniCPM-o 4.5 generalization

Use the local `openbmb/MiniCPM-o-4_5` snapshot, including its custom Python
modules and processor files. Use a separate environment for this checkpoint
with the upstream Transformers 4.51.0 setup. Install the project's media
dependencies there as well.

```bash
python scripts/calibrate_vtw.py --model /path/to/MiniCPM-o-4_5 \
  --data-root /path/to/media --output-dir /path/to/calibration
python -m eval.runner --model /path/to/MiniCPM-o-4_5 \
  --data-root /path/to/media --output-dir /path/to/results \
  --arms qwen_uniform32 uniform_matched_k_nf24 fasteromni_gate_seek_nf24 \
         fasteromni_off_nf24 fasteromni_full_nf24 --vtw-layers SELECTED_LAYER
```

Replace `SELECTED_LAYER` with the selected count from
`calibration_summary.json`. Calibration defaults to the frozen 25 questions
in `data/calib_25.jsonl` and checks video disjointness against
`data/expanded_holdout.jsonl`. The script selects the earliest tested layer
whose equally weighted dataset KL mean is at most 0.003. The
`qwen_uniform32` arm ID uses the supplied model with uniform 32-frame-cap
sampling. When both NF24 reuse arms are selected, the runner writes
`identity_pairs.json` with their input and generated-token parity checks.

### Extending to Custom Backbones (`register_backend`)

Implement your model-specific helpers and run calibration in the same Python process as registration. The backend matches both the checkpoint identifier and the loaded model. VTW requires a supported decoder layout and the backend's visual token mask.

```python
from fasteromni import ModelBackend, register_backend
from my_model import CustomModel, generate_answer, load_checkpoint, prepare_request
from scripts.calibrate_vtw import main

class CustomBackend(ModelBackend):
    name = "custom"
    def matches(self, model):
        return isinstance(model, CustomModel) or str(model) == "/models/custom"
    def load_model(self, model_dir, dtype):
        return load_checkpoint(model_dir, dtype)
    def prepare_inputs(self, model, processor, selected, question):
        return prepare_request(model, processor, selected, question)
    def generate(self, model, processor, inputs, *, max_new_tokens):
        return generate_answer(model, processor, inputs, max_new_tokens=max_new_tokens)

if __name__ == "__main__":
    register_backend(CustomBackend())
    main()
```

Return `(model, processor, audio_extractor)`, `PreparedModelInputs`, and `GenerationOutput` from the three implementation helpers. For encoder reuse, implement `encoder_cache_config` with encoder paths and a compatible cache signature mode. Run the wrapper with the same flags as `scripts/calibrate_vtw.py`, for example `python calibrate_custom.py --model /models/custom --data-root /path/to/media --output-dir outputs/custom_vtw`.

## 📂 Repository Structure

<details open>
<summary><b>Clean modular layout aligned with paper §3–§5</b></summary>

```text
FasterOmni/
├── fasteromni/                  # Core inference engine (§4.1–§4.4)
│   ├── pipeline.py              # FasterOmniPipeline & dual-threshold GOP gating
│   ├── backends.py              # Model backend registry and inference contracts
│   ├── minicpm_backend.py        # MiniCPM-o interleaved media input and generation
│   ├── encoder_cache.py         # Cross-question EncoderCache
│   ├── prefetch_buffer.py       # Process-isolated PrefetchRingBuffer
│   ├── cpu_worker.py            # Spawn/Pipe CPU media worker
│   ├── cpu_prepare.py           # Model-free frame selection & media preparation
│   ├── time_alignment.py        # Video-audio temporal alignment
│   ├── token_manager.py         # Unified visual-token reduction dispatcher
│   ├── modules/                 # Zero-decode GOP parser & Seek-first I-frame decoder
│   └── token_plugins/           # VTW19, 25-question KL calibration, Qwen bridge
├── baselines/                   # Head-to-head comparison implementations
│   ├── fastv/                   # FastV (K=2, R=50%) + upstream AST parity check
│   ├── focus/                   # FOCUS BLIP-ITM isolated subprocess adapter
│   ├── omnizip/                 # OmniZip joint audio-visual token compression
│   └── divprune/                # DivPrune max-min visual token selection
├── analysis/
│   └── codecsight_mv_audit/     # §3 Table 1: PyAV motion-vector availability audit
├── eval/                        # Unified GPU runner & 766-video offline verifier
├── configs/                     # Declarative YAML configs (default, no-floor, sweep)
├── data/                        # Frozen 1,322-question manifests & SHA256 provenance
│   └── calib_25.jsonl            # Disjoint VTW calibration cohort
├── results/                     # Verified JSON/JSONL summaries (< 1.2 MB)
│   └── MINICPMO45_GENERALIZATION_1322.json
├── scripts/                     # demo.py, kick_the_tires.sh, eval & figure scripts
│   ├── calibrate_vtw.py          # Select a withdrawal layer by next-token KL
│   └── run_minicpm_generalization.py  # Staged five-arm GPU experiment
├── assets/                      # Light/dark SVG banners & result figures
└── tests/                       # Unit, gating-regression & packaging smoke tests
```

</details>

---

## 📖 Citation

If you find **FasterOmni** useful in your research or deployment, please consider citing our [paper](https://arxiv.org/abs/2612.46762):

```bibtex
@article{zhang2026fasteromni,
  title   = {{FasterOmni}: Training-Free Codec-Aware and Pipeline-Accelerated Inference for Omnimodal Video Reasoning},
  author  = {Zhang, Haodong and Xu, Rui},
  journal = {arXiv preprint arXiv:2612.46762},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.46762}
}
```

## 🙏 Acknowledgements

FasterOmni builds upon and compares against open-source work from [Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B), [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5), **VTW** (AAAI 2025), [FastV](https://github.com/pkunlp-icler/FastV) (ECCV 2024), **FOCUS** (ICLR 2026), **OmniZip** (CVPR 2026), **DivPrune**, **CodecSight** (`arXiv:2604.06036`), and [PyAV](https://github.com/PyAV-Org/PyAV).

## 📄 License

Released under the [MIT License](LICENSE).
