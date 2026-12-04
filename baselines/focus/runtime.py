"""Dedicated BLIP environment IPC, bounded exact owned-process cleanup."""
from __future__ import annotations
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import tempfile
import time
import numpy as np
from .selector import FocusSelector, DecordIndexedReader


class IPCScorer:
    def __init__(self, configpath):
        self.configpath = Path(configpath).resolve()
        self.config = json.loads(self.configpath.read_text())
        self.temp = tempfile.TemporaryDirectory(prefix="focus_scorer_")
        self.stderr = open(Path(self.temp.name) / "worker.stderr.log", "w+")
        self.closed = False
        self.request_count, self.forward_ms = 0, 0.0
        self.responses = []
        worker = Path(__file__).with_name("scorer_worker.py")
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        self.process = subprocess.Popen([self.config["worker_python"], str(worker), "--config", str(self.configpath)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1,
            start_new_session=True, env=env)
        self.owned_pgid = self.process.pid
        if os.getpgid(self.process.pid) != self.owned_pgid:
            raise RuntimeError("Scorer requires an isolated owned process group")
        ticket_dir = os.environ.get("FOCUS_OWNED_TICKETS_DIR")
        if ticket_dir:
            def proc_identity(pid):
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
                return dict(pid=pid, starttime=str(fields[19]), pgid=int(fields[2]), session=int(fields[3]))
            directory = Path(ticket_dir)
            directory.mkdir(parents=True, exist_ok=True)
            ticket = dict(identity=proc_identity(self.process.pid), parent_identity=proc_identity(os.getpid()), kind="focus_scorer")
            destination = directory/f"focus_{self.process.pid}.json"
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(ticket))
            os.replace(temporary, destination)
        self.startup_receipt = None
        self.receive_buffer = b""
        try:
            ready = self._receive(float(self.config.get("startup_timeout_seconds", 180)))
            if ready.get("event") != "ready":
                raise RuntimeError("Scorer did not report ready")
            self.startup_receipt = ready
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.receive_buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("FOCUS scorer IPC deadline exceeded")
                block = os.read(self.process.stdout.fileno(), 65536)
                if not block:
                    self.stderr.flush()
                    self.stderr.seek(0)
                    raise RuntimeError("FOCUS scorer exited: " + self.stderr.read()[-3000:])
                self.receive_buffer += block
                if len(self.receive_buffer) > 8 * 1024 * 1024:
                    raise RuntimeError("FOCUS scorer IPC response exceeds 8 MiB limit")
        line, self.receive_buffer = self.receive_buffer.split(b"\n", 1)
        started = time.perf_counter()
        response = json.loads(line)
        self.last_response_decode_ms = (time.perf_counter() - started) * 1000
        return response

    def __call__(self, reader, question_stem, indices):
        if self.closed:
            raise RuntimeError("Scorer is closed")
        self.request_count += 1
        decode_started = time.perf_counter()
        pixels, _ = reader.read(indices)
        reader_decode_ms = (time.perf_counter() - decode_started) * 1000
        path = Path(self.temp.name) / f"pixels_{self.request_count}.npy"
        encode_started = time.perf_counter()
        np.save(path, pixels, allow_pickle=False)
        ipc_payload_encode_ms = (time.perf_counter() - encode_started) * 1000
        request = dict(op="score", id=self.request_count, pixels_path=str(path), question_stem=question_stem)
        try:
            roundtrip_started = time.perf_counter()
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            response = self._receive(float(self.config.get("timeout_seconds", 120)))
            response["ipc_roundtrip_ms"] = (time.perf_counter() - roundtrip_started) * 1000
            response["ipc_response_decode_ms"] = self.last_response_decode_ms
            response["ipc_payload_encode_ms"] = ipc_payload_encode_ms
            response["reader_decode_ms"] = reader_decode_ms
            if response.get("id") != self.request_count or response.get("error"):
                raise RuntimeError("FOCUS scorer response failed: " + str(response))
            timing_fields = ("scorer_forward_ms", "worker_payload_load_ms", "model_input_preprocess_ms",
                "model_input_transfer_ms", "score_postprocess_ms", "worker_request_ms")
            if response.get("scorer_timing_scope") != "model_call_only" or any(
                    not isinstance(response.get(key), (int, float)) or isinstance(response.get(key), bool)
                    or not math.isfinite(float(response[key])) or float(response[key]) < 0 for key in timing_fields):
                raise RuntimeError("FOCUS scorer response has an invalid pure-model timing contract")
            self.forward_ms += float(response.get("scorer_forward_ms", 0))
            self.responses.append({key:value for key,value in response.items() if key!="scores"})
            return response["scores"]
        except BaseException:
            self.close()
            raise
        finally:
            path.unlink(missing_ok=True)

    def timing_summary(self):
        """Persist worker-reported forward time separately from selector/IPC time."""
        fields = ("id", "scorer_forward_ms", "worker_payload_load_ms", "model_input_preprocess_ms",
                  "model_input_transfer_ms", "score_postprocess_ms", "worker_request_ms",
                  "ipc_payload_encode_ms", "ipc_roundtrip_ms", "ipc_response_decode_ms", "reader_decode_ms",
                  "scorer_timing_scope", "scorer_timer_backend", "mode", "device", "finite_scores")
        calls = [{key: row.get(key) for key in fields} for row in self.responses]
        return {"scorer_forward_ms_total": float(self.forward_ms),
                "scorer_forward_ms_calls": calls, "scorer_request_count": self.request_count,
                "timing_source": "worker_response.scorer_forward_ms",
                "timing_scope": "model_call_only",
                "selector_and_ipc_time_excluded": True}

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"op":"close"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=.5)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                # Popen owns this exact child, and start_new_session makes its
                # process group independent. No name-based process discovery.
                if self.process.poll() is None:
                    os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if self.process.poll() is None:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()
        # The caller owns the entire dedicated session from its creation. A
        # subprocess can outlive a leader; retain and stop the original PGID.
        try:
            os.killpg(self.owned_pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        self.stderr.close()
        self.temp.cleanup()


@dataclass
class FocusRuntime:
    selector: FocusSelector
    reader_factory: object
    close: object
    startup_receipt: dict


def build_focus_runtime(configpath, *, allow_mock=False):
    """Explicit runtime construction; ordinary imports construct no scorer."""
    config = json.loads(Path(configpath).read_text())
    if config.get("mode", "official") != "official" and not allow_mock:
        raise ValueError("Mock FOCUS scorer is restricted to explicit engineering tests")
    scorer = IPCScorer(configpath)
    return FocusRuntime(FocusSelector(scorer), DecordIndexedReader, scorer.close, scorer.startup_receipt)
