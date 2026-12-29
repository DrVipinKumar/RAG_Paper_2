"""Crash-safe helpers for resumable runs: atomic writes and JSONL journals.

Every file that marks progress is written to a temporary file in the same
folder, flushed to disk and then renamed over the destination. A crash can
therefore leave the old file or the new file, but never a half-written one.
"""
import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def _tmp(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    return Path(name)


def _fsync(path):
    with open(path, "r+b") as f:
        f.flush()
        os.fsync(f.fileno())


def atomic_bytes(data, path):
    p = Path(path)
    tmp = _tmp(p)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_text(text, path):
    atomic_bytes(text.encode("utf-8"), path)


def atomic_json(obj, path, **kw):
    atomic_text(json.dumps(obj, **kw), path)


def atomic_csv(df, path, index=False):
    p = Path(path)
    tmp = _tmp(p)
    try:
        comp = "gzip" if p.name.endswith(".gz") else None
        df.to_csv(tmp, index=index, compression=comp)
        _fsync(tmp)
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, **kw)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


def read_jsonl(path):
    """Reads a journal, dropping a truncated last line left by a crash."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    break
    except OSError:
        pass
    return rows


def append_jsonl(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rewrite_jsonl(path, rows):
    atomic_text("".join(json.dumps(r, ensure_ascii=False, default=float) + "\n" for r in rows), path)
