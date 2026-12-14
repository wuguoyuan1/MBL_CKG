# MBL_CKG

**Method-level software bug localization based on a code knowledge graph**

MBL_CKG aligns structural information from Java source code with text from bug reports to rank candidate methods for each report. This repository provides the full experimental pipeline, from knowledge graph construction and representation learning to localization evaluation, along with tools for running ablation studies and summarizing results.

[Quick Start](#quick-start) · [Reproducing the Experiments](#reproducing-the-experiments) · [Ablation Studies](#ablation-studies) · [Repository Structure](#repository-structure) · [Tests](#tests)

## Method Overview

- **Code knowledge graph:** Parses Java source code to extract code entities, relationships, and method locations.
- **Query reformulation:** Combines rule-based identification and CodeBERT candidate scoring to extract and weight query terms from bug reports.
- **Representation and alignment:** Uses TransH to learn graph embeddings and Word2Vec to represent queries, then learns a cross-modal projection matrix W.
- **Method-level localization:** Computes similarities in the aligned space, aggregates them into method scores, and evaluates the rankings using Top-1, Top-5, Top-10, MAP, and MRR.

![MBL_CKG framework overview](docs/images/mbl-ckg-framework-en.png)

<p align="center">MBL_CKG framework overview</p>

## Datasets

The repository contains bug report XML files and supplementary description JSON files for the three projects below. The pipeline automatically clones each source repository and builds a source snapshot at a pinned commit.

| Dataset | XML reports | Source repository |
| --- | ---: | --- |
| AspectJ | 593 | `eclipse/org.aspectj` |
| SWT | 4,151 | `eclipse-platform/eclipse.platform.swt` |
| Eclipse_Platform_UI | 6,495 | `eclipse-platform/eclipse.platform.ui` |

The pinned commits are defined in `SNAPSHOT_COMMITS` in [config.py](config.py). The table lists raw report counts. Only reports with resolvable method-level ground truth are evaluated. The metrics file records the evaluated report count as `n`.

## Quick Start

### 1. Set up the environment

The recorded experiments used **Windows and CPython 3.13.5**. Dependency versions are pinned in [requirements.txt](requirements.txt). Install Git, clone this repository, and enter its root directory.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, use the commands below to create and activate the virtual environment. Experimental reproducibility on these platforms has not been verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the remaining commands from the repository root with the virtual environment activated.

### 2. Run the full pipeline

```bash
python run.py --stage all --dataset AspectJ
```

On the first run, the pipeline clones source repositories, loads CodeBERT, and generates models and intermediate artifacts. It requires access to GitHub and Hugging Face or the corresponding local caches.

Run the pipeline on the other two datasets:

```bash
python run.py --stage all --dataset SWT
python run.py --stage all --dataset Eclipse_Platform_UI
```

### 3. View the results

The pipeline prints evaluation results to the terminal and saves them to `cache/metrics_<dataset>.json`. The `<dataset>` placeholder is the lowercase dataset name, as in `cache/metrics_aspectj.json`.

The metrics file records Top-1, Top-5, Top-10, MAP, MRR, the evaluated report count, and run information. Existing ablation tables are available for the [full-data training protocol](docs/ablation-tables.md) and the [70% training protocol](docs/ablation-tables-h0.7.md).

## Reproducing the Experiments

### Run individual stages

The full pipeline runs the stages in the order shown below. You can also run a stage individually after generating the artifacts it requires from earlier stages.

| Stage | Purpose | Main output (AspectJ example) |
| --- | --- | --- |
| `kg` | Parse source code and build the code knowledge graph | `cache/kg_aspectj.json` |
| `transh` | Train graph embeddings | `cache/transh_aspectj.npz` |
| `query` | Reformulate bug report queries | `cache/queries_aspectj.json` |
| `align` | Train the cross-modal projection matrix | `cache/alignment_aspectj.npz` |
| `eval` | Rank methods and compute metrics | `cache/metrics_aspectj.json` |

```bash
python run.py --stage kg --dataset AspectJ
python run.py --stage transh --dataset AspectJ
python run.py --stage query --dataset AspectJ
python run.py --stage align --dataset AspectJ
python run.py --stage eval --dataset AspectJ
```

### Training and evaluation protocols

| Protocol | Argument | Training and evaluation for W | Projection and metrics directory |
| --- | --- | --- | --- |
| Full-data training (default) | `--w-train-frac 1.0` | Train W on all reports and evaluate on the same set | `cache/` |
| Chronological split | `--w-train-frac 0.7` | Sort reports by time, train W on the first 70%, and evaluate on the remaining reports | `cache/h0.7/` |

Run the chronological split protocol:

```bash
python run.py --stage all --dataset AspectJ --w-train-frac 0.7
```

The split applies to the projection matrix W. Both protocols use the same knowledge graph and query artifacts. The default full-data protocol evaluates on reports also used for training, so its metrics do not measure generalization to an independent test set.

### Default configuration

| Setting | Default |
| --- | --- |
| Random seed | `42` |
| Embedding dimension | `300` |
| TransH training epochs | `50` |
| Alignment training epochs | `100` |
| Query representation | Word2Vec |
| Aggregation | Arithmetic mean of the scores of triples associated with the method itself |
| Candidate methods | Methods in the files listed in the bug report's `files` field |

Add `--all-candidates` to search across all methods. Report results from this setting separately because it changes the candidate set used for evaluation. See [config.py](config.py) for the full configuration and run `python run.py --help` for command-line options.

For reproducible comparisons, keep dependency versions, data, source snapshots, and model revisions consistent. The pipeline uses `microsoft/codebert-base` at the revision pinned in `Config.codebert_revision`. If the model fails to load, the default query candidate scorer falls back to a simpler scoring method. NLTK corpus availability also affects stop-word and word-form processing, so keep it consistent across runs.

## Ablation Studies

Ablation studies use the same implementation as the main pipeline and switch components through configuration options. First run the main pipeline for the corresponding dataset and training protocol to generate baseline metrics and shared artifacts.

| Axis | Comparison | Variant tags |
| --- | --- | --- |
| A | Rule-based identification, CodeBERT scoring, and class/package score decay | `a_rule_only`, `a_cb_only`, `a_decay` |
| B | Word2Vec vs. CodeBERT query vectors | `b_cb_vec` |
| C | Remove cross-modal projection W | `c_no_W` |
| D | Maximum vs. attention-based aggregation | `d_max`, `d_attn<tau>` |
| E | Remove query reformulation | `e_nqr` |
| F | Remove the relation term and use entities only | `f_nri`, `f_nri_entities` |
| G | Train W on a chronological split | `g_heldout` |
| H | Method entity term and its weight | `h_entity`, `h_entity_x2`, `h_entity_x0.5`, `h_entity_only` |

Run an individual ablation axis or a specific variant:

```bash
python run.py --ablate --axis A --dataset AspectJ
python run.py --ablate --tag d_attn0.3 --dataset AspectJ
```

Run all ablation axes under the 70% training protocol:

```bash
python run.py --stage all --dataset AspectJ --w-train-frac 0.7
python run.py --ablate --axis all --dataset AspectJ --w-train-frac 0.7
```

Axis G requires a training fraction of `0.7`. Under the default full-data protocol, run axes A, B, C, D, E, F, and H individually. Running `--axis all` with the default fraction stops at axis G because the protocols differ.

Variant outputs are identified by their tags, as in `metrics_aspectj.a_rule_only.json`. Rerunning the query, alignment, or evaluation stage recomputes its outputs. These stages do not support resuming from checkpoints.

### Summarize the results

```bash
python render_ablation.py
```

The script reads `cache/ablation_<dataset>.json` and summary files in the protocol-specific subdirectories to generate Markdown tables such as `docs/ablation-tables.md` and `docs/ablation-tables-h0.7.md`. The attention temperature table includes only the temperature values that were run.

## Repository Structure

```text
.
├── dataset/                 # Bug report XML and supplementary descriptions for the three projects
├── docs/                    # Framework diagram and ablation results tables
├── tests/                   # Pipeline, component, and regression tests
├── alignment.py             # Cross-modal alignment
├── config.py                # Experiment settings, source snapshots, and variant definitions
├── evaluate.py              # Ground truth resolution and metric calculation
├── java_parse.py            # Java source parsing
├── kg_builder.py            # Code knowledge graph construction
├── localizer.py             # Method-level scoring and ranking
├── query_reformulator.py    # Query reformulation and CodeBERT scoring
├── render_ablation.py       # Ablation result summaries and table generation
├── repo_manager.py          # Source repository cloning and Git history access
├── run.py                   # Entry point for the main pipeline and ablation studies
├── transh.py                # TransH embedding training
└── requirements.txt         # Pinned dependency versions
```

The pipeline creates `repos/` for source repositories and `cache/` for experimental artifacts. Both directories are excluded by `.gitignore`, along with `.venv/` and model files. After cloning the repository, run the pipeline to generate them. Word2Vec uses `cache/w2v_<dataset>.model`, so no separate model file is needed in the repository root.

## Tests

Run a smoke test for data loading and the pipeline entry point:

```bash
python -m pytest tests/test_run_smoke.py -q
```

Run tests that are not marked as slow, excluding the metric regression test that requires a complete set of local artifacts:

```bash
python -m pytest tests -m "not slow" --ignore=tests/test_ablation_regression.py
```

Once the default graphs, embeddings, queries, projections, and baseline metrics are available for all three datasets, run the metric regression test separately. This test reruns evaluation and rewrites the metrics files, using adjacent `.bak` files as references when available:

```bash
python -m pytest tests/test_ablation_regression.py -v
```
