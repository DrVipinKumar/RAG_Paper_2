"""Answers prepared prompts with a GGUF model (llama.cpp) in its own process.

Every answer is appended to a JSONL journal (`<condition>.generator.csv.gz.partial.jsonl`)
and flushed to disk, so if the worker is killed it resumes at the next unanswered
question. The final gzip CSV is written atomically only when the condition is complete.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from chunkrag.checkpoint import append_jsonl, atomic_csv, read_jsonl, rewrite_jsonl
from chunkrag.metrics import norm, scores

GEN_COLS = "config dataset qid doc retriever budget reader f1 em contains pred".split()


class Generator:
    SYSTEM = ("Answer the question using only the context. Give the shortest exact phrase from the context "
              "and nothing else.")

    def __init__(self, cfg):
        from llama_cpp import Llama
        self.llm = None
        g = cfg["generator"]
        self.llm = Llama(str(Path(cfg["paths"]["models"]) / g["model"]), n_ctx=g["budget"] * 2 + 512,
                         n_threads=cfg["threads"], n_gpu_layers=g.get("gpu_layers", 0), seed=0, verbose=False)

    def __call__(self, question, context):
        r = self.llm.create_chat_completion(
            [{"role": "system", "content": self.SYSTEM},
             {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question} /no_think"}],
            max_tokens=64, temperature=0.0)
        return r["choices"][0]["message"]["content"].split("</think>")[-1].strip()


def _key(x):
    return (str(x["dataset"]), str(x["qid"]), int(x["doc"]))


if __name__ == "__main__":
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    cfg = job["cfg"]
    llm = None
    for t in job["todo"]:
        t0 = time.time()
        partial = Path(t.get("partial") or (t["file"] + ".partial.jsonl"))
        done = {}
        for r in read_jsonl(partial):
            try:
                done[_key(r)] = r
            except (KeyError, TypeError, ValueError):
                continue
        rewrite_jsonl(partial, list(done.values()))     # drop any truncated last line
        pending = [x for x in t["items"] if _key(x) not in done]
        print(time.strftime("%H:%M:%S"), f"generator {t['condition']}: {len(done)}/{len(t['items'])} done, {len(pending)} pending", flush=True)
        if pending:
            if llm is None:
                llm = Generator(cfg)
            for x in pending:
                pred = llm(x["question"], x["context"])
                f, em = scores(pred, x["answers"])
                has = float(any(f" {norm(a)} " in f" {norm(pred)} " for a in x["answers"] if norm(a)))
                row = dict(config=t["condition"], dataset=x["dataset"], qid=x["qid"], doc=x["doc"], retriever="dense",
                           budget=cfg["generator"]["budget"], reader="generator", f1=f, em=em, contains=has, pred=pred)
                append_jsonl(partial, row)
                done[_key(x)] = row
        rows = [done[_key(x)] for x in t["items"] if _key(x) in done]
        if len(rows) != len(t["items"]):
            raise RuntimeError(f"generator {t['condition']}: {len(t['items']) - len(rows)} answers still missing")
        atomic_csv(pd.DataFrame(rows, columns=GEN_COLS), t["file"])
        if partial.exists():
            partial.unlink()
        print(time.strftime("%H:%M:%S"), f"generator {t['condition']}: finished in {time.time() - t0:.0f}s", flush=True)
