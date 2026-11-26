PYTHON ?= python
CONFIG ?= configs/default.yaml

.PHONY: setup data prepare templates train-yolo train-crnn train experiments plots gallery samples app test lint format

setup:
	$(PYTHON) -m pip install -r requirements-dev.txt

data:
	$(PYTHON) -m data.download --config $(CONFIG)

prepare:
	$(PYTHON) -m data.prepare_yolo --config $(CONFIG)
	$(PYTHON) -m data.prepare_crops --config $(CONFIG)

templates:
	$(PYTHON) -m data.build_char_templates --config $(CONFIG)

train-yolo:
	$(PYTHON) -m deep.train_yolo --config $(CONFIG)

train-crnn:
	$(PYTHON) -m deep.train_crnn --config $(CONFIG)

train: templates train-yolo

experiments:
	$(PYTHON) -m experiments.eval_subsets --config $(CONFIG)
	$(PYTHON) -m experiments.run_robustness --config $(CONFIG)

plots:
	$(PYTHON) -m analysis.plots --config $(CONFIG)

gallery:
	$(PYTHON) -m analysis.failure_gallery --config $(CONFIG) --pipeline classical --degradation motion_blur --level 3
	$(PYTHON) -m analysis.failure_gallery --config $(CONFIG) --pipeline deep --degradation motion_blur --level 4

samples:
	$(PYTHON) -m data.synthetic

app:
	$(PYTHON) app/app.py

test:
	$(PYTHON) -m pytest

lint:
	ruff check .
	black --check .

format:
	ruff check --fix .
	black .
