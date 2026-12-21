"""Packaging, configuration and dry-run checks without model weights."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_imports():
    for name in ("fasteromni", "baselines.fastv", "baselines.focus",
                 "baselines.omnizip", "baselines.divprune", "eval", "eval.evaluator"):
        importlib.import_module(name)
    from fasteromni import FasterOmniPipeline, __version__
    assert FasterOmniPipeline is not None
    assert __version__ == "1.0.0"


def test_yaml_configuration():
    config = yaml.safe_load((ROOT / "configs/fasteromni_default.yaml").read_text())
    assert config == {"n_min": 4, "n_floor": 24, "max_frames": 32,
                      "frame_keep_ratio": .5, "token_module": "vtw", "vtw_layers": 19,
                      "input_reuse": True, "async_prefetch": True, "encoder_reuse": True, "seed": 42}
    assert yaml.safe_load((ROOT / "configs/fasteromni_no_floor.yaml").read_text()) == {"n_floor": 0}
    assert yaml.safe_load((ROOT / "configs/nfloor_sweep.yaml").read_text())["floors"] == [0, 16, 18, 20, 24]


def test_demo_dry_run():
    command = [sys.executable, str(ROOT / "scripts/demo.py"), "--dry-run"]
    for gops, route, budget in [(6, "token_only", 32), (30, "frame_token", 24)]:
        run = subprocess.run([*command, "--gop-count", str(gops)], cwd=ROOT, check=True, capture_output=True, text=True)
        result = json.loads(run.stdout)
        assert (result["route"], result["frame_budget"]) == (route, budget)
        assert result["vtw_layers"] == 19
    command.extend(["--model", "openbmb/MiniCPM-o-4_5"])
    for flags, layers in (([], 22), (["--vtw-layers", "7"], 7)):
        run = subprocess.run([*command, *flags], cwd=ROOT, check=True, capture_output=True, text=True)
        assert json.loads(run.stdout)["vtw_layers"] == layers
    invalid = subprocess.run([*command, "--vtw-layers", "0"], cwd=ROOT, capture_output=True, text=True)
    assert invalid.returncode == 2 and "--vtw-layers must be positive" in invalid.stderr


def test_clean_repository():
    local_path = "/Users/" + "holeeast"
    for path in ROOT.rglob("*"):
        if {"__pycache__", ".git", ".venv", ".pytest_cache", "outputs"}.intersection(path.parts):
            continue
        assert ".bak" not in path.name
        if path.is_file() and path.suffix in {".py", ".json", ".jsonl", ".yaml", ".txt", ".md", ".sh", ".toml"}:
            assert local_path not in path.read_text(encoding="utf-8"), path
