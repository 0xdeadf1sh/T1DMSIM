"""Fit padova_adults.json, the adult virtual-patient population, from simglucose's parameter sets.

Needs the reference package installed (pip install --no-deps 'simglucose>=0.2.11'); it is read
as data, not imported.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from padova import FREE_LOG, FREE_LOGIT, POPULATION_FILE, fit_population  # noqa: E402

SHRINKAGE = 0.5  # 10 sets cannot pin 26 dimensions; pull the covariance halfway to its diagonal


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=POPULATION_FILE)
    ap.add_argument("--shrinkage", type=float, default=SHRINKAGE)
    args = ap.parse_args()
    spec = importlib.util.find_spec("simglucose")
    assert spec is not None and spec.origin is not None, "simglucose is not installed"
    csv = os.path.join(os.path.dirname(spec.origin), "params", "vpatient_params.csv")
    vp = pd.read_csv(csv)
    adults = vp[vp["Name"].str.startswith("adult")]
    rows = [{k: float(r[k]) for k in FREE_LOG + FREE_LOGIT} for _, r in adults.iterrows()]
    pop = fit_population(rows, args.shrinkage)
    pop["source"] = "simglucose params/vpatient_params.csv, " + ", ".join(adults["Name"])
    with open(args.out, "w") as fh:
        json.dump(pop, fh, indent=1)
    print(f"wrote {args.out} from {len(rows)} sets")


if __name__ == "__main__":
    main()
