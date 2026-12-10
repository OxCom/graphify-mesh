"""Whole-transaction lock (sync/locking.py) + the CLI's lock-held exit path."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from graphify_mesh.sync import cli, pipeline
from graphify_mesh.sync.config import Settings
from graphify_mesh.sync.locking import LockHeldError, transaction_lock

SRC_DIR = Path(__file__).resolve().parents[2] / "src"

# Child process that acquires the transaction lock, signals readiness by
# creating the `ready` file, then holds the lock until it is killed (or the
# safety timeout expires so a broken test can never leak a sleeper).
_HOLDER_SCRIPT = """
import sys
import time
from pathlib import Path

from graphify_mesh.sync.locking import transaction_lock

lock_path = Path(sys.argv[1])
ready_path = Path(sys.argv[2])

with transaction_lock(lock_path):
    ready_path.write_text("ok", encoding="utf-8")
    time.sleep(60)
"""


def _spawn_lock_holder(lock_path: Path, ready_path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", _HOLDER_SCRIPT, str(lock_path), str(ready_path)],
        env={"PYTHONPATH": str(SRC_DIR), "PATH": "/usr/bin:/bin"},
    )


def _wait_for_file(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError(f"lock-holder subprocess never signalled readiness via {path}")


def test_lock_held_by_another_process_raises_lock_held_error(tmp_path):
    lock_path = tmp_path / "locks" / "sync.lock"
    ready_path = tmp_path / "ready"
    holder = _spawn_lock_holder(lock_path, ready_path)
    try:
        _wait_for_file(ready_path)
        with pytest.raises(LockHeldError):
            with transaction_lock(lock_path):
                pass
    finally:
        holder.kill()
        holder.wait(timeout=10)


def test_lock_released_when_with_block_body_raises(tmp_path):
    lock_path = tmp_path / "sync.lock"

    with pytest.raises(RuntimeError, match="boom"):
        with transaction_lock(lock_path):
            raise RuntimeError("boom")

    # flock is held per open file description, so a second open()+flock in
    # this same process WOULD conflict if the first acquisition leaked.
    # Re-acquiring cleanly proves the finally-path released and closed it.
    with transaction_lock(lock_path):
        pass


def test_lock_released_after_clean_exit(tmp_path):
    lock_path = tmp_path / "sync.lock"
    with transaction_lock(lock_path):
        pass
    with transaction_lock(lock_path):
        pass


def test_cli_exits_3_when_lock_is_held(tmp_path, monkeypatch, capsys):
    """cli.main's LockHeldError branch: it must print to stderr and return
    exit code 3, never propagate the exception or return 0."""

    def _run_raising_lock_held(settings):
        raise LockHeldError("another graphify-mesh-sync run holds the lock")

    # cli.py does `from graphify_mesh.sync.pipeline import run`, so the name
    # to patch lives in the cli module namespace itself.
    monkeypatch.setattr(cli, "run", _run_raising_lock_held)

    exit_code = cli.main(
        [
            "--once",
            "--mesh-root",
            str(tmp_path / "mesh"),
            "--scan-root",
            str(tmp_path / "www"),
        ]
    )

    assert exit_code == 3
    captured = capsys.readouterr()
    assert "another graphify-mesh-sync run holds the lock" in captured.err


def test_lock_wait_acquires_when_holder_releases_within_wait(tmp_path):
    lock_path = tmp_path / "sync.lock"
    ready_path = tmp_path / "ready"
    holder = _spawn_lock_holder(lock_path, ready_path)
    try:
        _wait_for_file(ready_path)
        # Killing the holder closes its descriptor, which releases the flock.
        releaser = threading.Timer(1.0, holder.kill)
        releaser.start()
        started = time.monotonic()
        with transaction_lock(lock_path, wait_s=30):
            elapsed = time.monotonic() - started
        releaser.join()
    finally:
        holder.kill()
        holder.wait(timeout=10)
    assert 0.5 < elapsed < 30


def test_lock_wait_times_out_with_lock_held_error(tmp_path):
    lock_path = tmp_path / "sync.lock"
    ready_path = tmp_path / "ready"
    holder = _spawn_lock_holder(lock_path, ready_path)
    try:
        _wait_for_file(ready_path)
        started = time.monotonic()
        with pytest.raises(LockHeldError, match="still holds .* after waiting 1s"):
            with transaction_lock(lock_path, wait_s=1.0):
                pass
        elapsed = time.monotonic() - started
    finally:
        holder.kill()
        holder.wait(timeout=10)
    assert 0.9 < elapsed < 5


def test_lock_wait_zero_fails_fast(tmp_path):
    lock_path = tmp_path / "sync.lock"
    ready_path = tmp_path / "ready"
    holder = _spawn_lock_holder(lock_path, ready_path)
    try:
        _wait_for_file(ready_path)
        started = time.monotonic()
        with pytest.raises(LockHeldError) as excinfo:
            with transaction_lock(lock_path, wait_s=0):
                pass
        elapsed = time.monotonic() - started
    finally:
        holder.kill()
        holder.wait(timeout=10)
    assert elapsed < 0.5
    assert "after waiting" not in str(excinfo.value)


def _cli_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--once",
        "--mesh-root",
        str(tmp_path / "mesh"),
        "--scan-root",
        str(tmp_path / "www"),
        *extra,
    ]


@pytest.mark.parametrize(("extra", "expected"), [((), 0.0), (("--lock-wait", "30"), 30.0)])
def test_cli_lock_wait_reaches_settings(tmp_path, monkeypatch, extra, expected):
    seen: dict = {}

    def _capture(settings):
        seen["lock_wait_s"] = settings.lock_wait_s
        raise LockHeldError("held")

    monkeypatch.setattr(cli, "run", _capture)

    assert cli.main(_cli_args(tmp_path, *extra)) == 3
    assert seen == {"lock_wait_s": expected}


@pytest.mark.parametrize("value", ["-5", "nan", "inf", "abc"])
def test_cli_lock_wait_rejects_bad_values(tmp_path, value):
    with pytest.raises(SystemExit):
        cli.parse_args(_cli_args(tmp_path, "--lock-wait", value))


def test_run_passes_lock_wait_to_transaction_lock(tmp_path, monkeypatch):
    seen: dict = {}

    def _fake_lock(lock_path, wait_s=0.0):
        seen["wait_s"] = wait_s
        raise LockHeldError("held")

    monkeypatch.setattr(pipeline, "transaction_lock", _fake_lock)
    mesh_root = tmp_path / "mesh"
    settings = Settings.from_env(
        mesh_root=mesh_root,
        scan_roots=[tmp_path / "www"],
        registry_path=mesh_root / "bin" / "registry.json",
        dry_run=True,
        lock_wait_s=12.5,
    )

    with pytest.raises(LockHeldError):
        pipeline.run(settings)
    assert seen == {"wait_s": 12.5}
