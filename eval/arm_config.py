"""Declarative standalone comparison and ordered cache/prefetch ablation arms."""
from __future__ import annotations
from dataclasses import asdict, dataclass

from .experiment import FLOORS


@dataclass(frozen=True)
class Arm:
    name: str
    selector: str = "uniform"
    token_module: str = "none"
    cohort: str = "formal500"
    input_reuse: bool = False
    async_prefetch: bool = False
    encoder_reuse: bool = False
    frame_keep_ratio: float = .5
    max_frames: int = 32
    n_min: int = 4
    vtw_layers: int = 19
    visual_keep_ratio: float = .7
    audio_keep_ratio: float = .7
    max_new_tokens: int = 16
    seed: int = 42
    method_label: str = ""
    n_floor: int = 0

    def __post_init__(self):
        if self.n_floor < 0:
            raise ValueError("n_floor must be non-negative")
        if self.selector not in {"uniform", "uniform_matched_k", "gated", "forced_iframe", "focus"}:
            raise ValueError("Unknown frame selector")
        if self.async_prefetch and not self.input_reuse:
            raise ValueError("Async prefetch arm requires declared prepared-input reuse")
        if self.selector == "focus" and (self.input_reuse or self.async_prefetch or self.encoder_reuse):
            raise ValueError("Standalone FOCUS is question-conditioned with request reuse off")
        if self.max_frames != 32:
            raise ValueError("This frozen comparison uses the explicit 32-frame cap")
        if self.cohort not in {"formal500", "audio368", "mvbench238", "engineering96", "smoke18"}:
            raise ValueError("Unknown predeclared cohort")

    def asdict(self):
        return asdict(self)


MAIN_ARMS = (
    Arm("qwen_uniform32", method_label="ordinary_uniform_Qwen_32cap"),
    *(Arm(f"fasteromni_full_nf{floor}", selector="gated", token_module="vtw",
          input_reuse=True, async_prefetch=True, encoder_reuse=True, n_floor=floor,
          method_label="FasterOmni_VTW19_full_video_queue") for floor in (0, *FLOORS)),
    *(Arm(f"fasteromni_off_nf{floor}", selector="gated", token_module="vtw",
          n_floor=floor, method_label="FasterOmni_VTW19_request_reuse_off") for floor in FLOORS),
)

CACHE_ARMS = (
    Arm("cache_A", selector="gated", token_module="vtw", cohort="engineering96"),
    Arm("cache_B", selector="gated", token_module="vtw", cohort="engineering96", input_reuse=True),
    Arm("cache_C", selector="gated", token_module="vtw", cohort="engineering96", input_reuse=True, async_prefetch=True),
    Arm("cache_D", selector="gated", token_module="vtw", cohort="engineering96", input_reuse=True,
        async_prefetch=True, encoder_reuse=True),
)

GENERALIZATION_ARMS = (
    Arm("fasteromni_gate_seek_nf24", selector="gated", token_module="none", n_floor=24,
        method_label="FasterOmni_GateSeek_noVTW_request_reuse_off"),
    Arm("uniform_matched_k_nf24", selector="uniform_matched_k", token_module="none", n_floor=24,
        method_label="Uniform_MatchedK_nf24_sequential_noVTW"),
)

GATE_ARM = Arm("forced_iframe_mvbench", selector="forced_iframe", token_module="vtw", cohort="mvbench238",
               method_label="Forced_uniform_I_frames_VTW19_gate_disabled")
ALL_ARMS = MAIN_ARMS + CACHE_ARMS + (GATE_ARM,) + GENERALIZATION_ARMS


def cohort_rows(rows, cohort, engineering=None, smoke=None):
    selected = {"formal500": rows, "audio368": [r for r in rows if r["audio_present"]],
        "mvbench238": [r for r in rows if r["dataset"] == "MVBench"],
        "engineering96": engineering, "smoke18": smoke}[cohort]
    if selected is None:
        raise ValueError("Required frozen cohort missing")
    return list(selected)
