"""Download and independently verify the archive before acknowledging it to AutoDL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time

from eval.experiment import now, read_json, require_hash, write_json


def verify_extracted(root, ready):
    manifest_path = root / 'EXPORT_MANIFEST.json'
    require_hash(manifest_path, ready['manifest_sha256'])
    manifest = read_json(manifest_path)
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if len(manifest) != ready['files'] or actual != {*manifest, 'EXPORT_MANIFEST.json'}:
        raise RuntimeError('Export file inventory mismatch')
    for name, expected in manifest.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            raise RuntimeError(f'Unsafe export path: {name}')
        require_hash(path, expected)


def extract_verified(archive, destination, ready):
    require_hash(archive, ready['archive_sha256'])
    if destination.is_dir():
        verify_extracted(destination, ready)
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary) / 'contents'
        root.mkdir()
        seen = set()
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar:
                name = PurePosixPath(member.name)
                target = root / name
                if (not member.isfile() or name.is_absolute() or '..' in name.parts or not name.parts or
                        name in seen or not target.resolve().is_relative_to(root.resolve())):
                    raise RuntimeError(f'Unsafe export member: {member.name}')
                seen.add(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)
        verify_extracted(root, ready)
        root.rename(destination)


def export_result(ssh, remote, local, ready):
    archive = local / 'export.tgz'
    if not archive.exists():
        temp = local / 'export.tgz.download'
        with temp.open('wb') as output:
            subprocess.run([*ssh, f'cat {shlex.quote(str(remote / "export.tgz"))}'],
                           stdout=output, check=True, timeout=1800)
        require_hash(temp, ready['archive_sha256'])
        temp.replace(archive)
    destination = local / 'verified_results'
    extract_verified(archive, destination, ready)
    ack = dict(verified=True, archive_sha256=ready['archive_sha256'], manifest_sha256=ready['manifest_sha256'],
               files=ready['files'], local_path=str(destination.resolve()), timestamp=now())
    write_json(local / 'EXPORT_ACK.json', ack)
    remote_ack = shlex.quote(str(remote / 'EXPORT_ACK.json'))
    remote_temp = shlex.quote(str(remote / 'EXPORT_ACK.json.upload'))
    subprocess.run([*ssh, f'cat > {remote_temp} && mv {remote_temp} {remote_ack}'],
                   input=json.dumps(ack) + '\n', text=True, check=True, timeout=60)
    write_json(local / 'LOCAL_SYNC_COMPLETE.json', ack)
    print(f"Verified and acknowledged {ack['files']} files, archive SHA256 {ack['archive_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote', type=PurePosixPath, required=True)
    parser.add_argument('--local', type=Path, required=True)
    parser.add_argument('--port', type=int, default=22)
    parser.add_argument('--host', required=True)
    args = parser.parse_args()
    if not args.remote.is_absolute() or '..' in args.remote.parts or not 1 <= args.port <= 65535:
        parser.error('Use an absolute remote result path and a valid SSH port')
    args.local.mkdir(parents=True, exist_ok=True)
    ssh = ['ssh', '-p', str(args.port), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '--', args.host]
    ready_path = shlex.quote(str(args.remote / 'EXPORT_READY.json'))
    failure_path = shlex.quote(str(args.remote / 'FAILURE.json'))
    command = f'if test -f {ready_path}; then cat {ready_path}; elif test -f {failure_path}; then cat {failure_path}; fi'
    while True:
        try:
            response = subprocess.run([*ssh, command], capture_output=True, text=True, timeout=35)
        except subprocess.TimeoutExpired:
            response = None
        if response and response.returncode == 0 and response.stdout.strip():
            outcome = json.loads(response.stdout)
            if 'archive_sha256' not in outcome:
                raise SystemExit(f"Controller failed in {outcome['phase']}: {outcome['msg']}")
            try:
                export_result(ssh, args.remote, args.local, outcome)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print(f'Export transport interrupted, retrying: {error}', flush=True)
            else:
                return
        else:
            print(f'{now()} waiting for the AutoDL export', flush=True)
        time.sleep(20)


if __name__ == '__main__':
    main()
