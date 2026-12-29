import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunkrag import checkpoint as ck


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_atomic_json_and_csv_roundtrip(tmp_path):
    j = tmp_path / "state.json"
    ck.atomic_json({"done": ["squad"]}, j)
    assert ck.read_json(j) == {"done": ["squad"]}
    df = pd.DataFrame({"qid": ["001", "002"], "f1": [0.5, 1.0]})
    p = tmp_path / "rows.csv.gz"
    ck.atomic_csv(df, p)
    back = ck.read_csv(p, dtype={"qid": str})
    assert list(back.qid) == ["001", "002"]
    assert {x.name for x in tmp_path.iterdir()} == {"state.json", "rows.csv.gz"}  # no temp files left
    assert not any(x.name.endswith(".tmp") for x in tmp_path.iterdir())


def test_jsonl_journal_drops_truncated_tail(tmp_path):
    p = tmp_path / "j.jsonl"
    ck.append_jsonl(p, {"qid": "a", "f1": 1.0})
    ck.append_jsonl(p, {"nodes": [1, 2]})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"qid": "c", "f1":')          # simulated crash mid-write
    rows = ck.read_jsonl(p)
    assert rows == [{"qid": "a", "f1": 1.0}, {"nodes": [1, 2]}]
    ck.rewrite_jsonl(p, rows)
    assert ck.read_jsonl(p) == rows


def test_read_csv_tolerates_missing_and_empty(tmp_path):
    assert ck.read_csv(tmp_path / "nope.csv.gz") is None
    h = tmp_path / "header_only.csv"
    h.write_text("a,b\n")
    empty = ck.read_csv(h)
    assert empty is None or empty.empty


def test_dataset_validators_reject_broken_files(tmp_path):
    mod = _script("prepare_data")
    broken = tmp_path / "broken.json"
    broken.write_text('{"data": []}')
    for fn in (mod.validate_squad, mod.validate_covid, mod.validate_cuad):
        with pytest.raises(ValueError):
            fn(broken)
    junk = tmp_path / "junk.json"
    junk.write_text("not json")
    with pytest.raises(ValueError):
        mod.validate_squad(junk)


def test_model_validator_checks_hash_and_format(tmp_path):
    mod = _script("download_models")
    assert mod.valid(tmp_path / "missing.onnx", "bge/model.onnx")[0] is False
    bad = tmp_path / "model.onnx"
    bad.write_bytes(b"not the real weights")
    assert mod.valid(bad, "bge/model.onnx")[0] is False
    tok = tmp_path / "tokenizer.json"
    tok.write_text('{"model": {"type": "BPE"}}')
    assert mod.valid(tok, "bge/tokenizer.json")[0] is True
    tok.write_text('{"wrong": 1}')
    assert mod.valid(tok, "bge/tokenizer.json")[0] is False
