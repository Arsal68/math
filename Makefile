# Common jobs. `make help` lists them.
.PHONY: help install data train evaluate test stress lint serve docker clean all

PYTHON ?= python3

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

install:  ## install pinned runtime + dev dependencies
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

data:  ## download the datasets that are reachable, with checksums
	$(PYTHON) scripts/download_data.py

train:  ## train the classifier and calibrate it (~10 min on 2 CPU cores)
	$(PYTHON) train.py

evaluate:  ## full evaluation + results/REPORT.md
	$(PYTHON) evaluate.py

test:  ## unit tests (no model needed)
	$(PYTHON) -m pytest tests -q --ignore=tests/stress

stress:  ## the full stress sweep (needs a trained model)
	STRESS_PER_CATEGORY=25 $(PYTHON) -m pytest tests/stress -q

lint:  ## style check
	$(PYTHON) -m ruff check .

serve:  ## production server on :8000
	$(PYTHON) app.py --serve

docker:  ## build the container image
	docker build -t math-solver .

clean:  ## remove caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf .pytest_cache

all: data train evaluate test  ## everything, in order
