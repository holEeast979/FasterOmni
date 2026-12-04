"""Python 3.10 public spawn/Pipe worker with bounded native-call isolation.

The existing Prefetch ProcessPool runs light supervisors. Each supervisor owns
one recyclable CPU decoder process. Future.cancel is never used as a native
decoder kill. Process.terminate/kill/join target exactly that owned process.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing as mp
import os
import pickle
import signal
import subprocess
import tempfile
import threading
import time
import traceback
import uuid


_SPAWN_ENV_LOCK = threading.RLock()


@contextmanager
def cpu_spawn_environment(temp_dir=None):
    # spawn imports the main module before the target runs. The launch-time
    # environment is therefore CPU-only from the child's first instruction.
    names = {"CUDA_VISIBLE_DEVICES": "", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if temp_dir is not None:
        names.update(TMPDIR=str(temp_dir), TEMP=str(temp_dir), TMP=str(temp_dir))
    with _SPAWN_ENV_LOCK:
        old = {name: os.environ.get(name) for name in names}
        os.environ.update(names)
        try:
            yield
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


class CPUWorkerError(RuntimeError):
    def __init__(self, reason, *, video_path=None, worker_pid=None, detail=""):
        self.reason, self.video_path, self.worker_pid, self.detail = reason, video_path, worker_pid, detail
        super().__init__(f"{reason}: video={video_path!r} worker_pid={worker_pid} {detail}")

    def __reduce__(self):
        return _restore_error, (type(self), self.reason, self.video_path, self.worker_pid, self.detail)


class CPUWorkerTimeout(CPUWorkerError):
    pass


def _restore_error(error_type, reason, video_path, worker_pid, detail):
    return error_type(reason, video_path=video_path, worker_pid=worker_pid, detail=detail)


@dataclass
class CPUWorkerResult:
    result: object
    worker_ms: float
    worker_pid: int


def _decoder_loop(connection, max_tasks, nonce, temp_dir):
    # POSIX sessions bind CLI children (e.g. ffmpeg) to this exact owned group.
    # READY is sent before any selector task/import and must be verified first.
    os.setsid()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(temp_dir)
    tempfile.tempdir = str(temp_dir)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        connection.send(dict(event="READY", worker_pid=os.getpid(), pgid=os.getpgrp(), sid=os.getsid(0), nonce=nonce, temp_dir=str(temp_dir)))
        from .cpu_prepare import execute_selector
        for _ in range(max_tasks):
            task = connection.recv()
            if task is None:
                return
            started = time.perf_counter()
            try:
                result = execute_selector(task["selector_name"], task["selector_module"], task["selector_qualname"], task["kwargs"])
                # Plain pickle bytes avoid Torch multiprocessing shared-storage
                # file descriptors tied to a terminated producer's lifetime.
                payload = pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
                response = dict(ok=True, payload=payload, worker_ms=(time.perf_counter()-started)*1000)
            except BaseException as error:
                response = dict(ok=False, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(), worker_ms=(time.perf_counter()-started)*1000)
            response.update(call_id=task["call_id"], worker_pid=os.getpid())
            connection.send(response)
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


class IsolatedCPUWorker:
    def __init__(self, max_tasks=16):
        if int(max_tasks) < 1:
            raise ValueError("max_tasks must be positive")
        self.max_tasks = int(max_tasks)
        self._process = self._connection = None
        self._tasks_done = 0
        self._lock = threading.RLock()
        self.events = []
        self._closed = False
        self._owned_group = None
        self._temporary = None

    def _event(self, event, **fields):
        self.events.append(dict(event=event, at=time.perf_counter(), **fields))
        self.events[:] = self.events[-64:]

    @staticmethod
    def _linux_starttime(pid):
        if not os.path.isdir("/proc"):
            return None
        try:
            with open(f"/proc/{pid}/stat") as handle:
                return handle.read().rsplit(")", 1)[1].strip().split()[19]
        except (FileNotFoundError, ProcessLookupError):
            return None

    def _start(self, ready_timeout=5.0):
        if os.name != "posix" or not all(hasattr(os, name) for name in ("setsid", "getpgid", "getsid", "killpg")):
            raise CPUWorkerError("posix_worker_group_required")
        context = mp.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        temporary = tempfile.TemporaryDirectory(prefix="fasteromni_cpu_prepare_")
        nonce = uuid.uuid4().hex
        process = context.Process(target=_decoder_loop, args=(child, self.max_tasks, nonce, temporary.name), daemon=True)
        self._process, self._connection, self._temporary = process, parent, temporary
        self._owned_group = None
        try:
            with cpu_spawn_environment(temporary.name):
                process.start()
            child.close()
            if not parent.poll(ready_timeout):
                raise CPUWorkerError("worker_ready_timeout", worker_pid=process.pid)
            ready = parent.recv()
            pid = process.pid
            if (ready.get("event") != "READY" or ready.get("worker_pid") != pid or ready.get("pgid") != pid
                    or ready.get("sid") != pid or ready.get("nonce") != nonce or ready.get("temp_dir") != temporary.name
                    or pid == os.getpgrp() or os.getpgid(pid) != pid or os.getsid(pid) != pid):
                raise CPUWorkerError("worker_ready_identity_mismatch", worker_pid=pid)
            self._owned_group = dict(worker_pid=pid, pgid=pid, sid=pid, nonce=nonce, starttime=self._linux_starttime(pid), temp_dir=temporary.name)
            self._tasks_done = 0
            self._event("ready", **self._owned_group)
        except BaseException:
            child.close()
            self._stop(force=True)
            raise
        self._process, self._connection, self._tasks_done = process, parent, 0
        self._event("spawn", worker_pid=process.pid, pgid=self._owned_group["pgid"], temp_dir=temporary.name)

    def _group_identity_valid(self, owned):
        pid, pgid = owned["worker_pid"], owned["pgid"]
        if pgid != pid or owned["sid"] != pid or pgid == os.getpgrp():
            return False
        actual_start = self._linux_starttime(pid)
        if owned["starttime"] is not None and actual_start is not None and actual_start != owned["starttime"]:
            return False
        try:
            return os.getpgid(pid) == pgid and os.getsid(pid) == owned["sid"]
        except ProcessLookupError:
            # A verified leader can exit while its inherited CLI group remains.
            # A surviving PGID reserves that original identity. A reused live
            # leader would have been rejected by the start/session checks above.
            return True

    @staticmethod
    def _group_members(pgid):
        # Public numeric PID/PGID/state inventory; no executable names or fuzzy
        # matching. Z members are terminated and await their OS parent's reap.
        result = subprocess.run(["ps", "-axo", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=2)
        if result.returncode:
            raise CPUWorkerError("owned_group_inventory_failed", detail=result.stderr)
        members = []
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) == pgid:
                members.append((int(parts[0]), parts[2]))
        return members

    @classmethod
    def _group_running(cls, pgid):
        return [(pid, state) for pid, state in cls._group_members(pgid) if state[:1] not in {"Z", "X"}]

    @classmethod
    def _group_exists(cls, pgid):
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # Darwin can report EPERM for an already-empty/orphaned group. The
            # numeric inventory distinguishes it from a live denied target.
            return bool(IsolatedCPUWorker._group_running(pgid))

    def _signal_owned_group(self, owned, sig):
        if not self._group_identity_valid(owned):
            self._event("group_identity_refused", **owned, signal=int(sig))
            raise CPUWorkerError("owned_group_identity_mismatch", worker_pid=owned["worker_pid"])
        try:
            os.killpg(owned["pgid"], sig)
            self._event("group_signal", **owned, signal=int(sig))
        except ProcessLookupError:
            self._event("group_already_exited", **owned)
        except PermissionError as error:
            members = self._group_members(owned["pgid"])
            if any(state[:1] not in {"Z", "X"} for _, state in members):
                raise CPUWorkerError("owned_group_signal_denied", worker_pid=owned["worker_pid"], detail=str(members)) from error
            self._event("group_terminated_or_reaped", **owned, members=members)

    def _stop(self, force=False):
        process, connection = self._process, self._connection
        owned, temporary = self._owned_group, self._temporary
        self._process = self._connection = None
        self._owned_group = self._temporary = None
        pid = process.pid if process is not None else None
        retained = False
        try:
            if process is not None and pid is not None:
                if not force and process.is_alive():
                    try:
                        connection.send(None)
                    except (EOFError, BrokenPipeError, OSError):
                        pass
                    process.join(timeout=.3)
                if owned is not None:
                    # Group cleanup runs even when the leader has already exited.
                    self._signal_owned_group(owned, signal.SIGTERM)
                    self._event("terminate", worker_pid=pid, pgid=owned["pgid"])
                    process.join(timeout=.3)
                    if self._group_exists(owned["pgid"]):
                        self._signal_owned_group(owned, signal.SIGKILL)
                        self._event("kill", worker_pid=pid, pgid=owned["pgid"])
                    process.join(timeout=1)
                else:
                    self._event("unverified_group_no_signal", worker_pid=pid)
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=.3)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=1)
                remaining = self._group_running(owned["pgid"]) if owned is not None else []
                if process.is_alive() or remaining:
                    raise CPUWorkerError("owned_group_cleanup_incomplete", worker_pid=pid, detail=str(remaining))
                if not process.is_alive():
                    process.close()
        except BaseException:
            # Preserve the exact handle/verified identity for an explicit retry;
            # quarantine this worker so new tasks cannot enter a failed teardown.
            if process is not None and pid is not None:
                self._process, self._connection, self._owned_group = process, connection, owned
                self._closed = True
                retained = True
                self._event("cleanup_incomplete", worker_pid=pid, pgid=owned["pgid"] if owned else None)
            raise
        finally:
            if connection is not None and not retained:
                connection.close()
            if temporary is not None:
                path = temporary.name
                temporary.cleanup()
                self._event("temp_removed", worker_pid=pid, temp_dir=path)
            if not retained:
                self._event("closed", worker_pid=pid, pgid=owned["pgid"] if owned else None)

    def run(self, selector_name, selector_module, selector_qualname, kwargs, timeout=30.0):
        if timeout <= 0:
            raise ValueError("CPU worker timeout must be positive")
        with self._lock:
            if self._closed:
                raise CPUWorkerError("cpu_worker_closed", video_path=kwargs.get("video_path"))
            if self._process is None or not self._process.is_alive() or self._tasks_done >= self.max_tasks:
                self._stop()
                self._start()
            process = self._process
            call_id = uuid.uuid4().hex
            task = dict(call_id=call_id, selector_name=selector_name, selector_module=selector_module,
                        selector_qualname=selector_qualname, kwargs=dict(kwargs))
            video_path = kwargs.get("video_path")
            started = time.perf_counter()
            self._event("task_start", worker_pid=process.pid, call_id=call_id, video_path=video_path)
            try:
                self._connection.send(task)
                if not self._connection.poll(timeout):
                    pid = process.pid
                    self._event("timeout", worker_pid=pid, call_id=call_id, video_path=video_path)
                    self._stop(force=True)
                    raise CPUWorkerTimeout("prepare_timeout", video_path=video_path, worker_pid=pid)
                response = self._connection.recv()
            except CPUWorkerTimeout:
                raise
            except (EOFError, BrokenPipeError, OSError) as error:
                pid = process.pid
                self._stop(force=True)
                raise CPUWorkerError("prepare_process_failure", video_path=video_path, worker_pid=pid, detail=str(error)) from error
            self._tasks_done += 1
            if response.get("call_id") != call_id:
                pid = process.pid
                self._stop(force=True)
                raise CPUWorkerError("prepare_response_identity", video_path=video_path, worker_pid=pid)
            self._event("task_done", worker_pid=response["worker_pid"], call_id=call_id, video_path=video_path,
                        elapsed_ms=(time.perf_counter()-started)*1000, ok=response["ok"])
            if not response["ok"]:
                raise CPUWorkerError("prepare_error", video_path=video_path, worker_pid=response["worker_pid"], detail=response["error"] + "\n" + response["traceback"])
            result = pickle.loads(response["payload"])
            return CPUWorkerResult(result, float(response["worker_ms"]), int(response["worker_pid"]))

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()


_SUPERVISOR_WORKER = None


def supervised_cpu_prepare(selector_name, selector_module, selector_qualname, kwargs, timeout=30.0):
    global _SUPERVISOR_WORKER
    if _SUPERVISOR_WORKER is None:
        _SUPERVISOR_WORKER = IsolatedCPUWorker()
    return _SUPERVISOR_WORKER.run(selector_name, selector_module, selector_qualname, kwargs, timeout)
