# Chunking Matters

Code for "Chunking Matters: An Empirical Study of Document Segmentation Strategies and Their Impact on RAG Answer Quality".

The study compares seven chunking strategies at an equal context budget. It also re-runs four of them with a *length-matched placebo*: the same chunk lengths in random order. The gap between a strategy and its placebo is what good cut positions are worth. The gap between the placebo and fixed-size chunking is what the change in chunk length is worth.

## Run it

Python 3.10 to 3.13.

```
python -m venv .venv
.venv\Scripts\activate            (Linux or macOS: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py --config configs/quick.yaml     # smoke test
python run_all.py --config configs/main.yaml      # settings of the paper + manuscript build
```

`run_all.py` does everything in one command. Before the experiments it automatically
downloads the three datasets into `data/` and validates their structure (retrying on
mirrors, resuming partial downloads, and only keeping files that parse). It then
downloads the models into `models/` (verifying SHA-256 where known) and runs the
experiments, statistics, figures and finally `paper/build.py`, which writes
`paper/Chunking_Matters_Manuscript.docx` (needs pandoc and `python-docx`).
Individual stages can be run with `--stage download|experiments|analysis|paper`;
the old scripts (`scripts/prepare_data.py`, `scripts/download_models.py`) still work.

If `llama-cpp-python` does not install (it needs a C++ compiler when no wheel fits), set `generator: enabled: false` in the config. Everything except the generator check still runs.

A run can be stopped at any point and started again with the same command: it resumes
where it left off instead of starting from zero. Progress is checkpointed per dataset
(chunk indexing), per reader batch (every 24 answers), per generator question, and
sentence/query embeddings are cached on disk. All outputs are written atomically and
the per-configuration completion marker is written last, so a crash never leaves a
half-finished file that looks complete. `run_all.py` also retries an unexpected stop
in-process up to `--max-retries` times (default 3, with `--retry-delay` seconds), then
exits and tells you to run the same command again to continue. To redo statistics,
figures and manuscript only, use `--stage analysis` then `--stage paper`, or just
`--stage paper`. Delete the results folder to start from zero.

| Config | Purpose | Results folder |
|---|---|---|
| `quick.yaml` | checks the installation on 8 documents per set, not for reporting | `results_quick/` |
| `main.yaml` | the numbers in the paper; took about 4.5 hours on 2 CPU cores | `results/` |
| `laptop_full.yaml` | more questions, all 102 CUAD contracts, Qwen3-4B generator | `results_full/` |

## Intel Arc laptops

The embedder and the BERT reader run through OpenVINO, so Intel Arc and Iris graphics work with `device: GPU`; no Nvidia card is needed. `laptop_full.yaml` already sets this. Run `python scripts/download_models.py --generator-4b` first. The generator runs on the CPU unless you install a Vulkan or SYCL build of `llama-cpp-python` and add `gpu_layers: 99` under `generator`. This GPU path has not been tested by us; if it gives an error, set `device: CPU`.

GPU and CPU arithmetic differ slightly, so do not mix the two inside one results folder.

## Output files

| File | Content |
|---|---|
| `results.csv` | every configuration x dataset x retriever x budget |
| `summary_results.csv` | main comparison with 95% confidence intervals |
| `statistical_tests.csv` | paired tests: total, length and placement effects, Holm-corrected |
| `ablation_results.csv` | chunk size, overlap, semantic threshold, budget, retriever |
| `boundary_law.csv` | how often evidence was cut, observed and expected |
| `loss_stages.csv` | where each answer was lost |
| `variance_shares.csv`, `cost.csv`, `generator_results.csv`, `dataset_stats.csv` | supporting tables |
| `per_question/` | one row per question, for re-analysis |
| `figures/` | PNG (300 dpi) and PDF |

## Folder layout

```
configs/            run settings
scripts/            dataset and model download
src/chunkrag/       data, chunkers, models, retrieve, metrics, experiment, analysis, figures
tests/              unit tests
run_all.py          single entry point
paper/              manuscript source; `python paper/build.py` rebuilds the .docx from the CSV files
                    (needs pandoc and python-docx)
```

## Data and models

SQuAD v1.1 dev (CC BY-SA 4.0), COVID-QA and CUAD v1 (CC BY 4.0) are downloaded from their official GitHub repositories and are not included here. Check each licence before you share copies. Models: BGE-small-en-v1.5 (ONNX), BERT-base SQuAD from the ONNX model zoo, Qwen3-0.6B Q4_K_M. `download_models.py` checks the SHA-256 of each file.

`download_models.py` could not be tested where the paper was run, because Hugging Face was not reachable there; the same files were obtained from npm and GitHub mirrors. The hash check tells you if you have the same files.

## Two runs

`results/` holds the run reported in the paper (author's server). `results_repeat/` holds the same settings on a second machine; Section 7.4 of the paper compares them. `paper/build.py` reads both.
