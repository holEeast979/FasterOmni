import json
from types import SimpleNamespace

import pytest

from eval.experiment import read_json, write_json
from eval.evaluator import GlobalFatal
from scripts import run_minicpm_generalization as runner
from tests.support.gpu_export_monitor import extract_verified


def arm(accuracy, duration):
    return dict(accuracy_pct=accuracy, arm_wall_ms=duration)


@pytest.mark.parametrize(("baseline", "core", "full", "stopped"), [
    (arm(80, 150), arm(74.5, 100), arm(75, 100), False),
    (arm(80, 150), arm(75.5, 100), arm(75, 100), False),
    (arm(81, 150), arm(75, 100), arm(75, 100), True),
    (arm(80, 149), arm(75, 100), arm(75, 100), True),
    (arm(80, 150), arm(74.4, 100), arm(75, 100), True),
])
def test_stop_loss_boundaries(baseline, core, full, stopped):
    assert runner.stop_loss_gate(baseline, core, full)["stopped_early"] is stopped


def test_exact_mcnemar_uses_paired_ids():
    baseline = [dict(dataset="Video-MME", id=index, correct=True) for index in range(5)]
    trial = [dict(row, correct=False) for row in reversed(baseline)]
    assert runner.mcnemar_exact(baseline, trial) == 0.0625
    assert runner.mcnemar_exact(baseline, list(reversed(baseline))) == 1.0
    with pytest.raises(RuntimeError, match="matching question IDs"):
        runner.mcnemar_exact(baseline, trial[:-1])


def test_export_handshake_checks_archive_and_ack(tmp_path):
    result = tmp_path / "run"
    result.mkdir()
    (result / "payload.txt").write_text("GPU evidence\n")
    (result / "controller.log").touch()
    (result / "SHUTDOWN.lock").touch()
    (result / "EXPORT_ACK.json.upload").touch()
    ready = runner.package(result)
    assert ready["files"] == 1
    assert runner.verified_local_package(result) == ready
    assert runner.verified_export(result) is None
    extract_verified(result / "export.tgz", tmp_path / "verified", ready)
    assert (tmp_path / "verified/payload.txt").read_text() == "GPU evidence\n"
    write_json(result / "EXPORT_ACK.json", dict(ready, verified=True))
    assert runner.verified_export(result) == ready
    (result / "export.tgz").write_bytes(b"corrupted")
    assert runner.verified_export(result) is None


def test_export_rejects_symlinks(tmp_path):
    (tmp_path / "link").symlink_to(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="Symbolic link"):
        runner.package(tmp_path)


def test_controller_records_failure_for_shutdown_guard(tmp_path, monkeypatch):
    def fail(args, dataset, layers, limit):
        assert (dataset, layers, limit) == ("MVBench", 19, 2)
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(runner, "run_dataset", fail)
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        runner.controller(SimpleNamespace(result=tmp_path, model="model", data_root=tmp_path))
    receipt = read_json(tmp_path / "FAILURE.json")
    assert (receipt["phase"], receipt["msg"]) == ("smoke_2q", "GPU unavailable")
    assert not (tmp_path / "FULL_SUCCESS.json").exists()


def test_smoke_uses_disjoint_warmup_manifest(tmp_path):
    smoke = runner.cohort_samples(runner.SMOKE_DATASET, 2, tmp_path, runner.WARMUP)
    holdout = [row for dataset in runner.DATASET_COUNTS for row in runner.cohort_samples(dataset, None, tmp_path)]
    assert [row["id"] for row in smoke] == [row["id"] for row in runner.media_rows(runner.WARMUP, tmp_path)[:2]]
    assert len(holdout) == 1322
    assert {row["video_path"] for row in smoke}.isdisjoint(row["video_path"] for row in holdout)
    with pytest.raises(ValueError, match="frozen smoke_18.jsonl"):
        runner.cohort_samples(runner.SMOKE_DATASET, 2, tmp_path, runner.HOLDOUT)


def test_audit_identity_persists_failure_and_fails_closed(tmp_path):
    for arm, generated in ((runner.CORE, [32]), (runner.FULL, [33])):
        destination = tmp_path / arm
        destination.mkdir()
        row = dict(arm=arm, repetition=0, dataset="MVBench", id="example", status="ok",
                   frame_identity_hash="frames", position_hash="positions", input_ids_hash="inputs",
                   generated_ids=generated)
        (destination / "per_sample.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(GlobalFatal, match="Shared input identity/output changed"):
        runner.audit_identity(tmp_path)
    receipt, = read_json(tmp_path / "identity_pairs.json")
    assert receipt["passed"] is False and receipt["differing_ids"] == [["MVBench", "example"]]


def test_result_path_validation_is_portable_and_checks_overlap(tmp_path, monkeypatch):
    root, media, model = (tmp_path / name for name in ("repo", "data", "model"))
    for directory in (root, media, model):
        directory.mkdir()
    monkeypatch.setattr(runner, "ROOT", root)
    destination = tmp_path / "experiments" / "run"
    assert runner.validate_result_path(destination, media, str(model)) == destination
    assert runner.validate_result_path(destination, media, "openbmb/MiniCPM-o-4_5") == destination
    with pytest.raises(ValueError, match="absolute path"):
        runner.validate_result_path(destination.relative_to(tmp_path), media, str(model))
    alias = tmp_path / "media-alias"
    alias.symlink_to(media, target_is_directory=True)
    for bad in (tmp_path, root, root / "run", media / "run", model / "run", alias / "run"):
        with pytest.raises(ValueError, match="overlaps protected path"):
            runner.validate_result_path(bad, media, str(model))
