"""Select manuscript observations from finalized aggregate receipts."""

import csv
import os
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / "source_data"
COHORTS = ("OpenBMI", "Stieger", "NETBCI")
RISK_COHORTS = ("Dreyer", "Stieger", "OpenBMI")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def output_dir(kind):
    root = Path(os.environ.get("FED_S_PBNP_OUTPUT", PAPER / "build"))
    directory = root / kind
    directory.mkdir(parents=True, exist_ok=True)
    return directory
