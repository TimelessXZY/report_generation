"""Temporarily stop the GPU-owning service, then restore its exact launch env.

The environment is preserved only in this process's memory. It is never logged
or serialized. Restore automatically after writer exit, or on restore.signal.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.core import save


def alive(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.split(') ', 1)[1][0] != 'Z'
    except FileNotFoundError:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pid', type=int, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    args = p.parse_args()
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    proc = Path(f'/proc/{args.pid}')
    command = [os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
    if command[1:] != ['-m', 'webapp.app']:
        raise ValueError('Only the identified report webapp service may be paused')
    cwd = os.readlink(proc/'cwd')
    # Preserve, without inspecting, printing, or writing out credential values.
    raw_env = (proc/'environ').read_bytes()
    launch_env = dict(os.fsdecode(x).split('=', 1) for x in raw_env.split(b'\0') if b'=' in x)
    stdout_path = os.readlink(proc/'fd/1')
    original = {'old_pid': args.pid, 'command': command, 'cwd': cwd, 'stdout_path': stdout_path,
                'authorization': 'User explicitly requested pausing the background service for GPU inference.',
                'environment_persistence': 'memory only; never serialized', 'paused_at': time.time()}
    restored = False

    def restore(*_):
        nonlocal restored
        if restored:
            return
        restored = True
        with open(stdout_path, 'ab', buffering=0) as log:
            child = subprocess.Popen(command, cwd=cwd, env=launch_env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(folder/'service_restored.json', {**original, 'new_pid': child.pid, 'restored_at': time.time()})
        print('Report service restarted, pid=' + str(child.pid), flush=True)

    signal.signal(signal.SIGTERM, lambda *_: (restore(), sys.exit(0)))
    signal.signal(signal.SIGINT, lambda *_: (restore(), sys.exit(0)))
    os.kill(args.pid, signal.SIGTERM)
    deadline = time.monotonic()+30
    while alive(args.pid):
        if time.monotonic() > deadline:
            raise RuntimeError('Service did not stop gracefully; no forced kill performed')
        time.sleep(.5)
    save(folder/'service_paused.json', original)
    print('Report service stopped; waiting for fresh GPU writer', flush=True)
    began = time.monotonic()
    try:
        while True:
            if (folder/'restore.signal').exists():
                break
            writer = folder/'writer_pid.json'
            if writer.exists():
                info = json.loads(writer.read_text())
                if not alive(info['pid']):
                    time.sleep(2)
                    break
            elif time.monotonic()-began > 900:
                print('No writer started in 15 minutes; restoring service', flush=True)
                break
            time.sleep(2)
    finally:
        restore()


if __name__ == '__main__':
    main()
