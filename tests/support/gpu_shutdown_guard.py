"""Power off AutoDL only after an authorized run and a verified local export."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from eval.experiment import AUTH, now, read_json, sha, write_json

EXPORT_ACK_TIMEOUT_SECONDS = 600
FAILURE_SHUTDOWN_GRACE_SECONDS = 180


def verified_local_package(result):
    ready_path = result / 'EXPORT_READY.json'
    if not ready_path.is_file():
        return None
    ready = read_json(ready_path)
    for field, filename in [('archive_sha256', 'export.tgz'), ('manifest_sha256', 'EXPORT_MANIFEST.json')]:
        target = result / filename
        if not ready.get(field) or not target.is_file() or sha(target) != ready[field]:
            return None
    return ready


def verified_export(result):
    ready = verified_local_package(result)
    ack_path = result / 'EXPORT_ACK.json'
    if ready is None or not ack_path.is_file():
        return None
    ack = read_json(ack_path)
    if ack.get('verified') is not True or ack.get('files') != ready['files']:
        return None
    for field in ('archive_sha256', 'manifest_sha256'):
        if ack.get(field) != ready[field]:
            return None
    return ready


def power_off(result, *, allow_dead_controller=False):
    """Both controller and guard use this lock, so an authorized trigger powers off once."""
    with (result / 'SHUTDOWN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = result / 'POWER_REQUEST.json'
        if receipt.exists() and read_json(receipt).get('exit_code') == 0:
            return True
        allowed_path = result / 'SHUTDOWN_ALLOWED.json'
        if not allowed_path.is_file():
            return False
        allowed = read_json(allowed_path)
        reason = allowed.get('reason', 'verified_export_ack')
        expected_ready = allowed.get('ready', allowed if 'archive_sha256' in allowed else None)
        success = result / 'FULL_SUCCESS.json'
        archive_sha = None
        export_ok = False
        if reason == 'verified_export_ack':
            if not success.is_file() or read_json(success).get('passed') is not True:
                return False
            ready = verified_export(result)
            if ready is None or ready != expected_ready:
                return False
            archive_sha = ready['archive_sha256']
            export_ok = True
        elif reason == 'export_ack_timeout':
            if not success.is_file() or read_json(success).get('passed') is not True:
                return False
            ready = verified_local_package(result)
            if ready is None or ready != expected_ready:
                return False
            archive_sha = ready['archive_sha256']
        elif reason == 'controller_failure_timeout':
            if not (result / 'FAILURE.json').is_file():
                return False
        elif reason == 'controller_unexpected_exit_timeout':
            if not allow_dead_controller:
                return False
        else:
            return False
        # AutoDL's shutdown endpoint is distributed as a shell script.
        command = ['/bin/bash', '/usr/bin/shutdown', '-h', 'now']
        evidence = dict(timestamp=now(), reason=reason, export_verified=export_ok,
                        archive_sha256=archive_sha, command=command)
        write_json(receipt, evidence)
        outcome = subprocess.run(command, check=False)
        write_json(receipt, dict(**evidence, exit_code=outcome.returncode))
        if outcome.returncode:
            print(f'Shutdown command returned {outcome.returncode}', flush=True)
        return outcome.returncode == 0


def controller_alive(pid):
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--auto-shutdown', action='store_true')
    parser.add_argument('--controller-pid', type=int)
    parser.add_argument('--failure-grace-seconds', type=int, default=FAILURE_SHUTDOWN_GRACE_SECONDS)
    args = parser.parse_args()
    if args.authorization != AUTH or not args.auto_shutdown:
        parser.error('Explicit experiment authorization and --auto-shutdown are required')
    abnormal_since = None
    abnormal_reason = None
    while True:
        dead = not controller_alive(args.controller_pid)
        if (args.result / 'SHUTDOWN_ALLOWED.json').exists() and power_off(args.result, allow_dead_controller=dead):
            return
        if (args.result / 'FAILURE.json').exists():
            if abnormal_since is None:
                abnormal_since = time.monotonic()
                abnormal_reason = 'controller_failure_timeout'
        elif dead and not (args.result / 'SHUTDOWN_ALLOWED.json').exists():
            if abnormal_since is None:
                abnormal_since = time.monotonic()
                abnormal_reason = 'controller_unexpected_exit_timeout'
        else:
            abnormal_since = None
            abnormal_reason = None
        if abnormal_since is not None and time.monotonic() - abnormal_since >= args.failure_grace_seconds:
            write_json(args.result / 'SHUTDOWN_ALLOWED.json',
                       dict(reason=abnormal_reason, timestamp=now(), grace_seconds=args.failure_grace_seconds))
            if power_off(args.result, allow_dead_controller=True):
                return
        time.sleep(5)


if __name__ == '__main__':
    main()
