"""Reading and writing checkpoint files.

A checkpoint is one JSON object::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "...", "payload": {...}}

``payload`` is ``Trainer.to_state()``; ``sha256`` is the hash of the payload written in a fixed
(sorted, compact) form, so a file that was cut short or edited by hand is detected instead of
silently resuming from a wrong state. Files are written to a temporary name first and then
renamed, so a crash never leaves a half-written checkpoint under the real name.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .training import Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged, or of another format version."""


def _digest(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(trainer: Trainer, path: str | os.PathLike[str]) -> None:
    """Write ``trainer`` to ``path`` atomically (temporary file, then rename)."""
    payload = trainer.to_state()
    document = {"format": FORMAT, "version": VERSION, "sha256": _digest(payload),
                "payload": payload}
    target = Path(path)
    directory = target.parent if str(target.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=directory)
    try:
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp creates 0600; give the usual permissions
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(document, fh, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> Trainer:
    """Read a checkpoint. Raises ``CheckpointError`` with a short reason if it cannot."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {target}") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint is a directory, not a file: {target}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {target}: {exc}") from None
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint is damaged (not valid JSON, maybe truncated): {target}") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise CheckpointError(f"not a shoplearn checkpoint: {target}")
    version = document.get("version")
    if version != VERSION:
        raise CheckpointError(
            f"checkpoint format version {version!r} is not supported (this program reads version {VERSION}): {target}")
    payload = document.get("payload")
    if not isinstance(payload, dict):
        raise CheckpointError(f"checkpoint is damaged (no payload): {target}")
    try:
        ok = document.get("sha256") == _digest(payload)
    except ValueError:
        ok = False
    if not ok:
        raise CheckpointError(f"checkpoint is damaged (checksum does not match): {target}")
    try:
        return Trainer.from_state(payload)
    except ValueError as exc:
        raise CheckpointError(f"checkpoint is damaged ({exc}): {target}") from None
