# Reproduction guide

## Available records

The repository provides aggregate CSV files, source checksums, and extracted run configurations.
Configuration files omit the author's local input and output paths.
Inspect the matching run directory before selecting settings.

## Implementation details

The reference scripts are preserved byte for byte.
Their dataset loaders replace the command-line data directory with fixed Windows paths.
The launcher changes only those path constants in memory.
It optionally changes the Config batch-size default in memory.
The stored reference files remain unchanged.

Preprocessing fits on the pre-test feature block, including rows later assigned to validation.
Home Credit uses application identifiers as an ordering proxy.
These identifiers do not establish actual event timestamps.

Reported PR-AUC values use scikit-learn average precision.
Pairwise Wilcoxon thresholds are unadjusted unless explicitly indicated.
Consult individual archives for model coverage and completed seed counts.
Home Credit Approach 2 at five percent labels has four completed seeds.
Some Home Credit low-label baselines are unavailable.
The BAF run labelled Approach 2 at one percent has risk guidance disabled.

Exploratory IEEE-CIS profiling selects an F1 threshold using test labels.
The resulting profiles describe internal attention patterns.
They have not received external analyst validation.

## Running

The base pipeline supports ordinary and risk-guided pretraining.
The graph pipeline adds batch-local graph processing.
Training commands create new experiments.
They are not guaranteed to recreate every historical value exactly.
Some archived settings differ from the current source defaults.
Package versions, GPU kernels, batch size, and run coverage affect comparisons.

The operational script imports the base implementation from its own directory.
Run it from reference after reviewing its arguments.
It may retrain when required artifacts or checkpoints are missing.
No operational or training experiments were executed to prepare this repository.

## Validation scope

Release preparation verifies source syntax, preserved-source hashes, and archive presence.
An end-to-end training validation and exact environment reconstruction remain outstanding.

## Recovered environment

The installed subtab_env package inventory and Conda export are available in [environment/](../environment/README.md). These capture the environment on 26 December 2026. Historical per-run package versions remain unconfirmed. No installation or model validation was run during recovery.
