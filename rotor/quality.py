"""Data quality report: how many injected defects the ETL caught, and whether the summary passes its schema."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

from .etl import SummarySchema

FRAME_COUNTS = {"out_of_range": "n_oor", "duplicate": "n_dup", "out_of_order": "n_ooo"}
DAY_TAGS = {"massflow_uncal": "massflow_uncal", "moisture_drift": "moisture_drift", "header_swap": "stale_width"}


def _tag(defect: str, channel) -> str:
    if defect == "gap":
        return "gap"
    if defect == "dtc_clear":
        return "dtc_cleared"
    if defect == "stuck":
        return f"stuck:{channel}"
    if defect == "loss_gain":
        return f"loss_gain:{channel}"
    return DAY_TAGS[defect]


def _has(flags: pd.Series, tag: str) -> pd.Series:
    return flags.fillna("").str.split(";").apply(lambda f: tag in f)


def quality_report(defect_log: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Per defect: units injected, units the ETL flagged or counted, and the recovery rate. Frame faults
    are counted per window (capped at the number injected there); window faults need the flag on their
    window; machine-day faults need it on any window of the day."""
    s = summary.set_index(["machine_id", "ts"])
    defects = {}
    for defect, g in defect_log.groupby("defect", sort=False):
        if defect in FRAME_COUNTS:
            k = g.groupby(["machine_id", "window_ts"]).n.sum()
            seen = s[FRAME_COUNTS[defect]].reindex(k.index).fillna(0).to_numpy()
            injected, detected = int(k.sum()), int(np.minimum(seen, k.to_numpy()).sum())
        elif defect in ("gap", "dtc_clear", "stuck"):
            hits = [bool(_has(s["flags"].reindex([(r.machine_id, r.window_ts)]), _tag(defect, r.channel)).any())
                    for r in g.itertuples()]
            injected, detected = len(hits), int(sum(hits))
        else:
            hits = []
            for r in g.itertuples():
                day = summary[(summary.machine_id == r.machine_id) & (summary.date == r.date)]
                hits.append(bool(_has(day["flags"], _tag(defect, r.channel)).any()))
            injected, detected = len(hits), int(sum(hits))
        defects[defect] = {"injected": injected, "detected": detected,
                           "recovery": detected / injected if injected else float("nan")}
    try:
        SummarySchema.validate(summary, lazy=True)
        schema = {"passed": True, "failures": {}}
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        schema = {"passed": False, "failures": fc.groupby("check").size().astype(int).to_dict()}
    tags = summary["flags"].fillna("").str.split(";").explode()
    return {"defects": defects, "schema": schema, "windows": int(len(summary)),
            "flagged_share": float((summary["flags"].fillna("") != "").mean()),
            "flags": tags[tags != ""].str.split(":").str[0].value_counts().astype(int).to_dict(),
            "frames": {d: int(summary[c].sum()) for d, c in FRAME_COUNTS.items()}}
