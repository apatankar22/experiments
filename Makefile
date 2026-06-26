VENV ?= .venv
PYTHON ?= python3
PY ?= $(VENV)/bin/python
PIP ?= $(PY) -m pip
OUT_DIR ?= outputs

.PHONY: help venv setup setup-analysis upgrade-pip run smoke clean

help:
	@echo "Targets:"
	@echo "  make setup          Create venv + run offline-safe smoke install"
	@echo "  make setup-analysis Install full scientific Python dependencies"
	@echo "  make upgrade-pip    Optional networked pip upgrade"
	@echo "  make run            Run the NHANES BMI-diabetes pipeline (writes to outputs/)"
	@echo "  make smoke          Compile all analysis modules without downloading data"
	@echo "  make clean          Remove venv + generated outputs"

venv:
	$(PYTHON) -m venv $(VENV)

upgrade-pip: venv
	$(PIP) install --upgrade pip

setup: venv
	$(PIP) install -r requirements.txt

setup-analysis: venv
	$(PIP) install -r requirements-analysis.txt

run:
	$(PY) main.py

smoke:
	$(PYTHON) -m py_compile data_download.py data_cleaning.py features.py validation.py statistical_models.py nonlinear_models.py figures.py tables.py main.py

clean:
	rm -rf $(VENV) $(OUT_DIR)
