#!/usr/bin/env bash
# Reproduce every number and figure in the README (a few minutes after the download).
set -euo pipefail
python src/download_data.py --out data
python src/extract_scenes.py --data data --out outputs/scenes.csv
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python src/compare_models.py --scenes outputs/scenes.csv --out outputs/model_comparison.json
PYTHONPATH=src python src/ablation.py
PYTHONPATH=src python src/keeper_choice.py
python src/lane_choice.py outputs/scenes.csv 1000
python src/make_figure.py
python src/keeper_next_action.py
PYTHONPATH=src python src/review_match.py --data data --match 1886347   # example: review list for one match
