# FraudStar

Tools for comparing tabular learning systems under limited labels and feature outages.

The repository includes independent subset encoders, attention fusion, risk guidance, and batch graph processing.
Seven baseline implementations support comparisons across three financial datasets.
Saved summaries and run settings provide an entry point for checking results.

## Study scope

FraudStar evaluates related learning configurations across transaction fraud, account fraud, and credit default datasets.
The experiments vary label availability and compare neural configurations with seven baselines.
Component ablations, paired comparisons, inference measurements, attention profiles, and feature blackouts examine different aspects of performance.

This repository accompanies that evaluation with source code, archived settings, and aggregate outputs.
[The experiment map](docs/EXPERIMENT_MAP.md) connects those records to the manuscript tables.
The original archive names identify the evaluated configurations throughout.

## Start with the saved outputs

Read [the reproduction guide](docs/REPRODUCIBILITY.md) before launching experiments.
The CSV files in results contain aggregate metrics and paired comparisons.
The configs directory records settings extracted from archived runs.
These files can be inspected without a GPU or dataset download.

## Install

Use a separate Python environment.

```sh
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux or macOS
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Installed versions have been recovered from the author's Conda environment.
See [the environment snapshot](environment/README.md) for package versions and installation notes.

## Run an experiment

Obtain the dataset files listed in [DATASETS.md](docs/DATASETS.md).
Use a new output directory for every experiment.

```sh
python tools/run_experiment.py --pipeline base --data-dir ./data/ieee-cis --dataset ieee_cis --out-dir ./outputs/ieee-base --seeds 42 --label-fracs 0.01 --no-baselines
```

Add --risk-guided for risk-guided pretraining.
Select --pipeline graph to enable the graph implementation.
Use --batch-size when reproducing an archived batch setting.
These commands initiate training and can take substantial time.
A single seed is an example command, not the complete benchmark.

## Files

| Path | Purpose |
| --- | --- |
| reference/ | Preserved training and operational scripts |
| tools/run_experiment.py | Runs training using your dataset folder and chosen batch size |
| configs/ | Archived run settings |
| results/ | Aggregate result CSV files |
| SOURCE_MANIFEST.json | Source checksums |
| docs/ | Dataset and reproduction instructions |

Original model names remain in the scripts and archives for traceability.
The operational script can train models when checkpoints are absent.
Its header contains development terminology that should be read alongside the current methodological documentation.

## Attribution

The implementation builds on established tabular learning methods and their software libraries.

This repository preserves its own code and experiment records.
Further release details belong in versioned release notes.

The project code is licensed under [Apache-2.0](LICENSE).
Dataset access follows each provider's terms.

## Citation

If you use this software, please cite the repository.

```bibtex
@software{mehtab_fraudstar_2026,
  author = {Mehtab, Zohayer and Jarif, Saad and Rahman, Samiur and Mobin, Md. Iftekharul},
  title = {{FraudStar} modular evaluation framework},
  year = {2026}
}
```

This citation identifies the software repository.
Paper publication details and an archival DOI can be added when available.
