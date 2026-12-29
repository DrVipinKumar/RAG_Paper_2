"""Downloads and validates the three public datasets into data/.

Safe to run again at any time. A dataset that is already present and passes
validation is kept. A partial download is resumed with HTTP Range requests,
downloads are retried on another mirror when possible, and a file is only
moved into place after it parses and passes validation. A crash therefore
never leaves a corrupt dataset that later looks complete.
"""
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DEFAULT = Path(__file__).parents[1] / "data"
RAW = "https://raw.githubusercontent.com/"
UA = {"User-Agent": "chunking-matters/1.0"}


# ---- validation -------------------------------------------------------------

def _walk_qa(data, expected=True):
    """Yields (article_count, question_count) after checking the SQuAD schema."""
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ValueError("missing top-level 'data' list")
    arts = data["data"]
    if not arts:
        raise ValueError("no articles")
    nq = 0
    for art in arts:
        if not isinstance(art, dict) or not isinstance(art.get("paragraphs"), list):
            raise ValueError("article without paragraphs")
        for p in art["paragraphs"]:
            ctx = p.get("context")
            if not isinstance(ctx, str) or not ctx:
                raise ValueError("paragraph without context")
            qas = p.get("qas")
            if not isinstance(qas, list):
                raise ValueError("paragraph without qas")
            for q in qas:
                nq += 1
                if q.get("question") is None:
                    raise ValueError("question without text")
                ans = q.get("answers") or []
                if expected and not ans:
                    raise ValueError(f"question {q.get('id')} has no answers")
                for a in ans:
                    txt, st = a.get("text", ""), a.get("answer_start")
                    if not isinstance(txt, str) or not isinstance(st, int):
                        raise ValueError(f"bad answer in question {q.get('id')}")
                    if st < 0 or st + len(txt) > len(ctx):
                        raise ValueError(f"answer span outside context in question {q.get('id')}")
    return len(arts), nq


def validate_squad(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    arts, nq = _walk_qa(data)
    if arts < 40 or nq < 5000:
        raise ValueError(f"SQuAD dev looks incomplete: {arts} articles, {nq} questions")
    return f"{arts} articles, {nq} questions"


def validate_covid(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    arts, nq = _walk_qa(data)
    if arts < 100 or nq < 500:
        raise ValueError(f"COVID-QA looks incomplete: {arts} articles, {nq} questions")
    return f"{arts} articles, {nq} questions"


def validate_cuad(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # CUAD has questions with no answer marked; data.load skips them.
    arts, nq = _walk_qa(data, expected=False)
    if arts < 100 or nq < 500:
        raise ValueError(f"CUAD test looks incomplete: {arts} contracts, {nq} questions")
    return f"{arts} contracts, {nq} questions"


# ---- download ---------------------------------------------------------------

def _download(url, part, log, retries=4):
    """Downloads url into part; resumes if part already holds some bytes."""
    delay = 2
    for attempt in range(1, retries + 1):
        start = part.stat().st_size if part.exists() else 0
        headers = dict(UA)
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", 200) or 200
                if start and status == 206:
                    mode = "ab"
                    got = start
                else:
                    mode, got = "wb", 0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                    f.flush()
                    os.fsync(f.fileno())
            if got == 0:
                raise IOError("empty response")
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():
                part.unlink(missing_ok=True)
                continue
            last = e
        except Exception as e:      # network error, timeout, short read
            last = e
        log(f"download attempt {attempt}/{retries} failed for {url}: {last}")
        if attempt < retries:
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(f"could not download {url}: {last}")


def _replace(src, dst):
    src, dst = Path(src), Path(dst)
    try:
        os.replace(src, dst)
    except OSError:
        # Windows can refuse a rename if another process holds dst open.
        dst.unlink(missing_ok=True)
        os.replace(src, dst)


def _prepare_json(name, urls, validate, root, log):
    final = root / name
    if final.exists():
        try:
            detail = validate(final)
            log(f"{name}: already present and valid ({detail})")
            return
        except Exception as e:
            log(f"{name}: existing file is invalid ({e}); downloading again")
            final.unlink(missing_ok=True)
    part = root / (name + ".part")
    last = None
    for url in urls:
        try:
            _download(url, part, log)
            detail = validate(part)
            _replace(part, final)
            log(f"{name}: downloaded and validated ({detail})")
            return
        except Exception as e:
            last = e
            log(f"{name}: mirror failed validation ({url}): {e}")
            part.unlink(missing_ok=True)
    raise RuntimeError(f"could not obtain a valid {name}: {last}")


def _prepare_cuad(urls, validate, root, log):
    final = root / "cuad-test.json"
    if final.exists():
        try:
            detail = validate(final)
            log(f"cuad-test.json: already present and valid ({detail})")
            return
        except Exception as e:
            log(f"cuad-test.json: existing file is invalid ({e}); downloading again")
            final.unlink(missing_ok=True)
    zpath = root / "cuad-data.zip.part"
    tmp = root / "cuad-test.json.part"
    last = None
    for url in urls:
        try:
            _download(url, zpath, log)
            with zipfile.ZipFile(zpath) as z:
                names = z.namelist()
                member = "test.json" if "test.json" in names else next(
                    (n for n in names if n.replace("\\", "/").endswith("/test.json") or n == "test.json"), None)
                if member is None:
                    raise ValueError(f"test.json not found in zip ({len(names)} entries)")
                raw = z.read(member)
            tmp.write_bytes(raw)
            detail = validate(tmp)
            _replace(tmp, final)
            zpath.unlink(missing_ok=True)
            log(f"cuad-test.json: downloaded and validated ({detail})")
            return
        except Exception as e:
            last = e
            log(f"cuad-test.json: mirror failed validation ({url}): {e}")
            zpath.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not obtain a valid cuad-test.json: {last}")


def ensure(root=None, log=print):
    """Makes sure all three datasets exist in root and are valid."""
    root = Path(root or DEFAULT)
    root.mkdir(parents=True, exist_ok=True)
    _prepare_json(
        "squad-dev-v1.1.json",
        [RAW + "rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json",
         "https://github.com/rajpurkar/SQuAD-explorer/raw/master/dataset/dev-v1.1.json"],
        validate_squad, root, log)
    _prepare_json(
        "COVID-QA.json",
        [RAW + "deepset-ai/COVID-QA/master/data/question-answering/COVID-QA.json",
         "https://github.com/deepset-ai/COVID-QA/raw/master/data/question-answering/COVID-QA.json"],
        validate_covid, root, log)
    _prepare_cuad(
        [RAW + "TheAtticusProject/cuad/main/data.zip",
         "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"],
        validate_cuad, root, log)
    log("datasets ready in " + str(root))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    ensure(root, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
