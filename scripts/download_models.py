"""Downloads the models into models/ and checks that every file is valid.

Add --generator-4b for the larger generator used by configs/laptop_full.yaml.
Safe to run again: valid files are kept, a corrupt or partial file is replaced,
and nothing is moved into place until its hash (or format) checks out.
"""
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

M = Path(__file__).parents[1] / "models"
SHA = {"bge/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
       "bertsquad-12.onnx": "5f0d96a9e6b8a4a2e59f9636f8bbad09ee8a0c58c8212027cc17c5fcc9659e55",
       "Qwen3-0.6B-Q4_K_M.gguf": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"}
REV = {"bge": "ea104dacec62c0de699686887e3f920caeb4f3e3",
       "qwen06": "50968a4468ef4233ed78cd7c3de230dd1d61a56b"}
BERT_URL = "https://media.githubusercontent.com/media/onnx/models/main/validated/text/machine_comprehension/bert-squad/model/bertsquad-12.onnx"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def valid(path, key=None):
    """Returns (ok, detail). Checks a known hash when one exists, otherwise the format."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False, "missing or empty"
    if key in SHA:
        got = sha256(p)
        if got != SHA[key]:
            return False, f"hash differs ({got[:12]}...)"
        return True, "sha256 ok"
    if p.name.endswith(".json"):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict) or "model" not in d:
                return False, "not a tokenizer file"
        except Exception as e:
            return False, f"bad json: {e}"
        return True, "tokenizer ok"
    if p.name.endswith(".gguf"):
        with open(p, "rb") as f:
            magic = f.read(4)
        if magic != b"GGUF" or p.stat().st_size < 100_000_000:
            return False, "not a complete GGUF file"
        return True, f"GGUF ok ({p.stat().st_size / 1e9:.2f} GB)"
    return True, "present"


def _hf_copy(repo, name, dest, rev):
    from huggingface_hub import hf_hub_download
    src = hf_hub_download(repo, name, revision=rev)
    tmp = dest.with_name(dest.name + ".part")
    shutil.copyfile(src, tmp)
    return tmp


def _url_copy(url, dest):
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "chunking-matters/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    return tmp


def ensure_file(dest, key, fetcher, log, retries=3):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, detail = valid(dest, key)
    if ok:
        log(f"{key or dest.name}: already present ({detail})")
        return
    if dest.exists():
        log(f"{key or dest.name}: existing file is invalid ({detail}); downloading again")
        dest.unlink(missing_ok=True)
    dest.with_name(dest.name + ".part").unlink(missing_ok=True)
    last = None
    delay = 2
    for attempt in range(1, retries + 1):
        tmp = None
        try:
            tmp = fetcher(dest)
            ok, detail = valid(tmp, key)
            if not ok:
                raise ValueError(detail)
            os.replace(tmp, dest)
            log(f"{key or dest.name}: downloaded ({detail})")
            return
        except Exception as e:
            last = e
            log(f"{key or dest.name}: attempt {attempt}/{retries} failed: {e}")
            if tmp is not None and Path(tmp).exists():
                Path(tmp).unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2, 30)
    raise RuntimeError(f"could not obtain {key or dest.name}: {last}")


def ensure(root=None, generator_4b=False, log=print):
    """Makes sure all models needed by the run exist in root and are valid."""
    root = Path(root or M)
    (root / "bge").mkdir(parents=True, exist_ok=True)
    jobs = [
        ("bge/model.onnx", lambda d: _hf_copy("Xenova/bge-small-en-v1.5", "onnx/model.onnx", d, REV["bge"])),
        ("bge/tokenizer.json", lambda d: _hf_copy("Xenova/bge-small-en-v1.5", "tokenizer.json", d, REV["bge"])),
        ("bertsquad-12.onnx", lambda d: _url_copy(BERT_URL, d)),
        ("Qwen3-0.6B-Q4_K_M.gguf", lambda d: _hf_copy("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf", d, REV["qwen06"])),
    ]
    if generator_4b:
        jobs.append(("Qwen3-4B-Q4_K_M.gguf", lambda d: _hf_copy("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", d, None)))
    for key, fetch in jobs:
        ensure_file(root / key, key, fetch, log)
    for f, h in SHA.items():
        got = sha256(root / f)
        if got != h:
            raise RuntimeError(f"{f}: hash differs after download ({got})")
        log(f"{f}: sha256 ok")
    log("models ready in " + str(root))


if __name__ == "__main__":
    ensure(M, "--generator-4b" in sys.argv, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
