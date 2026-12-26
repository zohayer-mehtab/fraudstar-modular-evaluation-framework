# Recovered environment

These records capture the installed Windows subtab_env environment on 26 December 2026.
The environment was identified by the author as the research interpreter.

environment.windows.yml is the Conda export with the machine-specific prefix removed.
installed-packages.json lists Python distribution versions read directly from installed metadata.
requirements-core.txt records the nine model dependencies separately.

The inventory reports XGBoost and pytorch-tabnet even though the Conda export omits them.
Use the inventory and core requirements alongside the Conda export.
PyTorch has a CUDA 13.0 build suffix. Installing that build requires its compatible package source.
This is an installed-environment snapshot, not a verified clean installation recipe.

Conda history records package transactions through 7 August 2026.
Pip modifications are not fully tracked by that history.
The snapshot does not independently establish package versions for every historical run.
No packages were installed or changed. No models or training jobs were run.
