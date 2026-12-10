"""Whole-transaction flock so concurrent graphify-mesh-sync runs cannot overlap."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import time
from collections.abc import Iterator
from pathlib import Path

log = logging.getLogger("graphify_mesh.sync")

# Retry interval while waiting for a held lock.
_LOCK_RETRY_S = 2.0


class LockHeldError(RuntimeError):
    """Raised when another run already holds the transaction lock."""


@contextlib.contextmanager
def transaction_lock(lock_path: Path, wait_s: float = 0.0) -> Iterator[None]:
    """Hold an exclusive flock on lock_path for the body of the with block.

    wait_s <= 0 raises LockHeldError at once when another run holds the lock.
    A positive wait_s polls with LOCK_NB until a monotonic deadline: a blocking
    flock would hang forever behind a stuck holder.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+")
    try:
        started = time.monotonic()
        deadline = started + wait_s
        waited = False
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if wait_s <= 0:
                    raise LockHeldError(
                        f"another graphify-mesh-sync run holds {lock_path}"
                    ) from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LockHeldError(
                        f"another graphify-mesh-sync run still holds {lock_path} "
                        f"after waiting {wait_s:g}s"
                    ) from exc
            if not waited:
                log.info("lock: another run holds %s; waiting up to %gs", lock_path, wait_s)
                waited = True
            time.sleep(min(_LOCK_RETRY_S, remaining))
        if waited:
            log.info(
                "lock: acquired %s after waiting %.1fs",
                lock_path,
                time.monotonic() - started,
            )
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()
