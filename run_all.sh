#!/usr/bin/env bash
# Reproduce every number and figure in the README (about 6 minutes after the download).
set -euo pipefail
python src/download_data.py --out data
python src/extract_scenes.py --data data --out outputs/scenes.csv
PYTHONPATH=src python src/compare_models.py --scenes outputs/scenes.csv --out outputs/model_comparison.json
PYTHONPATH=src python src/ablation.py
PYTHONPATH=src python src/keeper_choice.py
PYTHONPATH=src python src/horizon_check.py
python src/make_figure.py
python src/keeper_next_action.py
