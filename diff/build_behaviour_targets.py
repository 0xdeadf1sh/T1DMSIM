"""Per-subject behaviour metrics over MetaboNet, folded into population quantile targets.

Writes diff/behaviour_targets.json: for every metric and every modality group, the
subject count and the 10/25/50/75/90th percentiles. Needs pyarrow.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from behaviour_stats import Trace, metrics  # noqa: E402

COLS = ["id", "date", "CGM", "carbs", "bolus", "basal", "insulin_delivery_modality",
        "source_file", "age"]
QUANTILES = (10, 25, 50, 75, 90)
MIN_LOGGED_DAYS = 14
MIN_CARB_EVENTS = 30
MIN_CGM_COVERAGE = 0.3
ADULT_AGE = 18.0


def modality_group(mods: set) -> str:
    if mods == {"MDI"}:
        return "mdi"
    if "AID" in mods:
        return "aid"
    if "SAP" in mods:
        return "sap"
    return "unknown"


def read_subjects(paths: list) -> tuple[dict, dict, dict]:
    cgm, ev, meta = defaultdict(list), defaultdict(list), {}
    for path in paths:
        f = pq.ParquetFile(path)
        for rg in range(f.num_row_groups):
            t = f.read_row_group(rg, columns=COLS).to_pandas()
            t["tm"] = t.date.values.astype("datetime64[m]").astype(np.int64)
            for sid, g in t.groupby("id", observed=True, sort=False):
                key = f"{g.source_file.iloc[0]}:{sid}"
                ok = g.CGM.notna().values
                cgm[key].append(np.stack([g.tm.values[ok].astype(np.float64), g.CGM.values[ok]]))
                e = g[(g.carbs > 0) | (g.bolus > 0) | (g.basal > 0)]
                if len(e):
                    ev[key].append(e[["tm", "carbs", "bolus", "basal"]].to_numpy(np.float64))
                mt = meta.setdefault(key, {"src": g.source_file.iloc[0], "mods": set(), "age": None})
                mt["mods"].update(map(str, g.insulin_delivery_modality.dropna().unique()))
                if mt["age"] is None and g.age.notna().any():
                    mt["age"] = float(g.age.dropna().iloc[0])
        print("read", path, len(meta), "subjects", file=sys.stderr)
    return cgm, ev, meta


def subject_trace(cgm_parts: list, ev_parts: list, mdi: bool) -> Trace:
    """MetaboNet timestamps are local; an MDI subject's basal column holds injections."""
    c = np.concatenate(cgm_parts, axis=1)
    c = c[:, np.argsort(c[0], kind="stable")]
    t0 = c[0, 0] - c[0, 0] % 5
    grid = np.arange(t0, c[0, -1] + 5, 5)
    g = np.full(len(grid), np.nan)
    g[((c[0] - t0) // 5).astype(int)] = c[1]
    tr = Trace(t_min=grid - t0, cgm=np.clip(g, 40, 400), tod_offset_min=float(t0 % 1440))
    e = np.concatenate(ev_parts)
    for tm, cb, bo, ba in e[np.argsort(e[:, 0], kind="stable")]:
        if cb > 0:
            tr.carbs.append((tm - t0, cb, np.nan))
        if bo > 0:
            tr.bolus.append((tm - t0, bo))
        if ba > 0 and mdi:
            tr.basal.append((tm - t0, ba))
    day0 = int((t0 // 1440 + 3) % 7)
    tr.weekend_fn = lambda d: (day0 + d) % 7 >= 5
    return tr


def subject_metrics(paths: list) -> list:
    cgm, ev, meta = read_subjects(paths)
    out = []
    for key, mt in meta.items():
        if not cgm[key] or not ev[key] or (mt["age"] is not None and mt["age"] < ADULT_AGE):
            continue
        group = modality_group(mt["mods"])
        tr = subject_trace(cgm[key], ev[key], group == "mdi")
        if len(tr.carbs) < MIN_CARB_EVENTS or np.mean(~np.isnan(tr.cgm)) < MIN_CGM_COVERAGE:
            continue
        m = metrics(tr)
        if m["logged_days"] < MIN_LOGGED_DAYS:
            continue
        m.update(src=mt["src"], group=group)
        out.append(m)
    return out


def quantiles(subjects: list, name: str) -> dict:
    x = np.array([s[name] for s in subjects if np.isfinite(s.get(name, np.nan))], float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), **{f"p{q}": float(np.percentile(x, q)) for q in QUANTILES}}


def build(subjects: list) -> dict:
    groups = {"all": subjects, **{g: [s for s in subjects if s["group"] == g]
                                  for g in ("mdi", "sap", "aid")}}
    names = [k for k, v in subjects[0].items() if isinstance(v, float) or isinstance(v, int)]
    names = [n for n in names if n != "logged_days"]
    prof = {}
    for g, ss in groups.items():
        h = np.sum([s["meal_hour_hist"] for s in ss], axis=0).astype(float)
        prof[g] = (h / h.sum()).round(5).tolist()
    return {
        "source": "MetaboNet (public subset), adults or age unknown",
        "selection": {"min_logged_days": MIN_LOGGED_DAYS, "min_carb_events": MIN_CARB_EVENTS,
                      "min_cgm_coverage": MIN_CGM_COVERAGE},
        "n": {g: len(ss) for g, ss in groups.items()},
        "sources": {src: sum(s["src"] == src for s in subjects)
                    for src in sorted({s["src"] for s in subjects})},
        "metrics": {n: {g: quantiles(ss, n) for g, ss in groups.items()} for n in names},
        "meal_hour_profile": prof,
    }


def read_t1dmbak(path: str) -> tuple[Trace, str]:
    """A Polyphemus backup as one subject: latest revision per record, tombstones dropped."""
    latest: dict = {}
    tomb: set = set()
    samples: dict = {}
    tzs: list = []
    with gzip.open(path, "rt") as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            o = json.loads(line)
            t = o.get("t")
            if t == "sample" and "bg" in o:
                samples[o["ts"]] = o["bg"]
                tzs.append(o.get("tz", 0))
            elif t in ("meal", "dose"):
                if o["cid"] not in latest or o.get("ua", 0) >= latest[o["cid"]].get("ua", 0):
                    latest[o["cid"]] = o
            elif t == "tombstone":
                tomb.add(o["cid"])
    tz = float(np.median(tzs))
    ts = np.array(sorted(samples))
    t0 = int(ts[0])
    grid = np.arange(t0, ts[-1] + 1, 300000)
    cgm = np.full(len(grid), np.nan)
    cgm[((ts - t0) // 300000).astype(int)] = [samples[x] for x in ts]
    tr = Trace(t_min=(grid - t0) / 60000.0, cgm=np.clip(cgm, 40, 400),
               tod_offset_min=(t0 / 60000.0 + tz) % 1440)
    has_basal_injection = False
    for cid, o in latest.items():
        if cid in tomb:
            continue
        tm = (o["ts"] - t0) / 60000.0
        if o["t"] == "meal":
            tr.carbs.append((tm, float(o["g"]), float(o.get("gi", np.nan))))
        elif o.get("kd") == "BOLUS":
            tr.bolus.append((tm, float(o["u"])))
        elif o.get("kd") == "BASAL":
            tr.basal.append((tm, float(o["u"])))
            has_basal_injection = True
    off = tr.tod_offset_min
    day0 = int(((t0 / 60000.0 + tz - off) // 1440 + 3) % 7)  # 1970-01-01 was a Thursday
    tr.weekend_fn = lambda d: (day0 + d) % 7 >= 5
    return tr, "mdi" if has_basal_injection else "unknown"


def load_or_compute_subjects(paths: list, cache: str) -> list:
    if cache and os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    subjects = subject_metrics(paths)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w") as f:
            json.dump(subjects, f, default=float)
    return subjects


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metabonet", default=os.path.expanduser("~/metabonet"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "behaviour_targets.json"))
    ap.add_argument("--subjects-cache",
                    default=os.path.join(root, "scratch", "metabonet_subjects.json"),
                    help="per-subject MetaboNet metrics, reused when present; '' to disable")
    ap.add_argument("--extra-t1dmbak", action="append", default=[],
                    help="add a Polyphemus backup as a subject; never write the result to diff/")
    a = ap.parse_args()
    if a.extra_t1dmbak and os.path.abspath(a.out).startswith(os.path.abspath(
            os.path.dirname(__file__))):
        sys.exit("refusing: targets built from a personal backup do not go into diff/")
    paths = [os.path.join(a.metabonet, f) for f in ("train.parquet", "test.parquet")]
    subjects = load_or_compute_subjects([p for p in paths if os.path.exists(p)],
                                        a.subjects_cache)
    for path in a.extra_t1dmbak:
        tr, group = read_t1dmbak(path)
        m = metrics(tr)
        m.update(src="Polyphemus backup", group=group)
        subjects.append(m)
    targets = build(subjects)
    if a.extra_t1dmbak:
        targets["source"] += f" + {len(a.extra_t1dmbak)} Polyphemus backup(s)"
    with open(a.out, "w") as f:
        json.dump(targets, f, indent=1)
    print("wrote", a.out, targets["n"], file=sys.stderr)


if __name__ == "__main__":
    main()
