# Legacy Project Directory

This repository now targets the NHANES BMI-diabetes analysis pipeline located at the repository root.

Use the root workflow instead of the previous experimental PyTorch workflow:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-analysis.txt
python main.py
```

Or:

```bash
make setup
make setup-analysis
make run
```

Outputs are written to `outputs/`.
