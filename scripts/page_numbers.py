"""Fill the README and the case page from results/: a template holds {name:format} placeholders and every
number is read from the result files, so none is typed by hand.

Formats are Python's, plus {name:%d} for a percentage with d decimals and {name:w} for a count up to ten in words
({name:wf} for the feminine form in Portuguese). Portuguese swaps the separators.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml

_FIELD = re.compile(r"\{([a-z][a-z0-9_]*)(?::([^{}\s]*))?\}")
_OPEN, _CLOSE = "\x00", "\x01"


_WORDS = {"en": "zero one two three four five six seven eight nine ten".split(),
          "pt": "zero um dois três quatro cinco seis sete oito nove dez".split()}
_WORDS["ptf"] = ["zero", "uma", "duas"] + _WORDS["pt"][3:]


def _fmt(v, spec: str, lang: str) -> str:
    if spec in ("w", "wf"):
        k = int(round(v))
        words = _WORDS["ptf" if lang == "pt" and spec == "wf" else lang]
        return words[k] if 0 <= k <= 10 and k == v else str(v)
    if spec.startswith("%"):
        s = f"{100 * v:.{int(spec[1:] or 0)}f}%"
    else:
        s = format(v, spec)
    if lang == "pt":
        s = s.translate(str.maketrans({",": ".", ".": ","}))
    return s


def fill(template: str, nums: dict, lang: str) -> str:
    """Replace each {name:spec} with the formatted number; {{ and }} stay as literal braces."""
    t = template.replace("{{", _OPEN).replace("}}", _CLOSE)

    def one(m):
        name, spec = m.group(1), m.group(2) or ""
        if name not in nums:
            raise KeyError(f"{name} is not in the results")
        return _fmt(nums[name], spec, lang)

    return _FIELD.sub(one, t).replace(_OPEN, "{").replace(_CLOSE, "}")


SHORT = {"throughput_0.9_vs_0.7": "thr", "auto_on_vs_off": "auto", "blow_4h_vs_10h": "blow",
         "joint_vs_observed": "joint", "reduce_on_pressure_vs_observed": "reduce",
         "review_full_vs_partial": "review", "rotor_rpm_high_vs_low": "rpm", "wait_dew_vs_start_8h": "dew"}
RECOVERY = {"P1_reri": "reri", "P1_product_coefficient": "product", "P1_ai_norton_lagged": "ainorton",
            "P3_shap_top10_unsigned": "shap", "P3_shap_top10_candidates": "shapc"}
MC_FIELDS = {"truth": "truth", "mean": "mean", "emp_se": "sd", "bias": "bias", "mcse_bias": "mcse_bias", "coverage": "cov",
             "mcse_coverage": "mcse_cov", "rmse": "rmse", "width": "width", "n": "n"}


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _put(out: dict, key: str, v) -> None:
    """Numbers only: a missing or undefined value leaves the key out, so a template that uses it fails loudly."""
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)) and math.isfinite(v):
        out[key] = v


def _interval(out: dict, key: str, row: dict) -> None:
    _put(out, f"{key}_value", row.get("value"))
    _put(out, f"{key}_se", row.get("se"))
    _put(out, f"{key}_bias", row.get("bias"))
    _put(out, f"{key}_truth", row.get("truth"))
    ci = row.get("ci")
    if isinstance(ci, list) and len(ci) == 2:
        _put(out, f"{key}_lo", ci[0])
        _put(out, f"{key}_hi", ci[1])


def numbers(root: Path | str = ".", world: str = "world-v1", scenario: str = "a") -> dict:
    """Every number the README and the case page may quote, read from results/ under flat names."""
    root = Path(root)
    out: dict = {}
    cfg = yaml.safe_load((root / "configs" / "world.yaml").read_text(encoding="utf-8"))
    _put(out, "n_seasons", len(cfg["base"]["seasons"]))
    if cfg["base"].get("power_class"):
        _put(out, "n_power_classes", len(cfg["base"]["power_class"]["share"]))
    lo_hi = (cfg["base"].get("plug") or {}).get("downtime_min")
    if isinstance(lo_hi, list) and len(lo_hi) == 2:
        _put(out, "plug_min_lo", lo_hi[0])
        _put(out, "plug_min_hi", lo_hi[1])
    tdir = root / "results" / "truth" / world
    man = _load(tdir / "manifest.json") or {}
    _put(out, "n_machines", man.get("args", {}).get("machines"))
    _put(out, "truth_hours", sum(man.get("seconds", {}).values()) / 3600)
    _put(out, "truth_jobs", man.get("args", {}).get("jobs"))
    for row in _load(tdir / f"e2_{scenario}.json") or []:
        _put(out, f"e2_{SHORT.get(row['contrast'], row['contrast'])}_{row['outcome']}", row["value"])
        _put(out, f"e2_{SHORT.get(row['contrast'], row['contrast'])}_{row['outcome']}_mcse", row.get("mcse"))
    if "e2_thr_plugs_per_100h" in out:
        out["truth_thr"] = out["e2_thr_plugs_per_100h"]
    e4 = _load(tdir / f"e4_{scenario}.json")
    if e4:
        _put(out, "oracle_ha", e4["value"]["ha_equiv"])
        _put(out, "oracle_ha_mcse", e4.get("mcse"))
        for k, v in e4["constant_values"].items():
            _put(out, f"const_{k}_ha", v)

    pred = _load(root / "results" / "prediction" / f"{world}_{scenario}.json")
    if pred:
        test, train = pred.get("test", {}), pred.get("train", {})
        _put(out, "p_train_machines", train.get("machines"))
        _put(out, "p_train_seasons", len(train["seasons"]) if "seasons" in train else None)
        _put(out, "p_test_machines", test.get("machines"))
        _put(out, "test_windows", test.get("windows"))
        _put(out, "test_plugs", test.get("plugs"))
        for name, sc in (("p1", pred["P1"]["logit"]["scores"]), ("p3", pred["P3"]["scores"])):
            _put(out, f"{name}_auc30", sc.get("auc_30min"))
            _put(out, f"{name}_auc_next", sc.get("auc_next_window"))
            _put(out, f"{name}_brier", sc.get("integrated_brier"))
            _put(out, f"{name}_calib", sc.get("calibration_slope_30min"))
        _put(out, "p1_frailty_sd", pred["P1"]["logit"].get("frailty_sd"))
        for name, al in (("p1", pred.get("alarms", {}).get("P1_logit")), ("p3", pred.get("alarms", {}).get("P3_lgbm"))):
            if al:
                _put(out, f"{name}_warned", al.get("events_warned_10min"))
                _put(out, f"{name}_lead_min", al.get("median_lead_min"))
                _put(out, f"{name}_false_per_day", al.get("false_alarms_per_day"))
        _put(out, "n_pairs", len(pred.get("pairs_on_truth_scale", [])))
        rec = pred.get("interaction_recovery", {})
        _put(out, "n_true_pairs", len(rec.get("true", [])))
        for k, short in RECOVERY.items():
            if k in rec:
                found = rec[k]["found"]
                _put(out, f"rec_{short}_n", len(found))
                _put(out, f"rec_{short}_tp", round((rec[k]["precision"] or 0.0) * len(found)))
                _put(out, f"rec_{short}_recall", rec[k]["recall"])
        _put(out, "pred_minutes", sum(pred.get("seconds", {}).values()) / 60)

    cau = _load(root / "results" / "causal" / f"{world}_{scenario}.json")
    if cau:
        for m in ("C1", "C2", "C3", "C5", "C6", "C8"):
            if m in cau:
                _interval(out, m.lower(), cau[m])
        if "C4" in cau:
            _interval(out, "c4", cau["C4"]["truncated"])
            _interval(out, "c4u", cau["C4"]["untruncated"])
            for key, part in (("c4", "truncated"), ("c4u", "untruncated")):
                ess = re.search(r"([\d.]+) effective machines", cau["C4"][part].get("note", ""))
                if ess:
                    out[f"{key}_ess_machines"] = float(ess.group(1))
        if "C7" in cau:
            _put(out, "c7_pehe", cau["C7"].get("pehe_per_100h"))
        for k in ("valid_2sls", "invalid_2sls"):
            if k in cau.get("C9", {}):
                _interval(out, "c9_" + k.split("_")[0], cau["C9"][k])
        sens = cau.get("sensitivity", {})
        for k, short in (("e_value", "evalue"), ("e_value_ci_bound", "evalue_ci"), ("robustness_value", "rv"),
                         ("C2_as_risk_ratio", "rr"), ("baseline_plugs_per_100h", "baseline")):
            _put(out, f"sens_{short}", sens.get(k))
        pol = cau.get("policy")
        if pol:
            _put(out, "policy_ha", pol["value"]["ha_equiv"])
            _put(out, "policy_regret", pol.get("regret_ha_equiv"))
        for m, row in (cau.get("etl_bias") or {}).items():
            run = "diff" if m == "careless_minus_careful" else m
            for k, v in (row or {}).items():
                _put(out, f"etl_{run}_{k.lower()}", v.get("value") if isinstance(v, dict) else v)
                if isinstance(v, dict):
                    _put(out, f"etl_{run}_{k.lower()}_se", v.get("se"))
        _put(out, "causal_minutes", sum(cau.get("seconds", {}).values()) / 60)
    sets = _load(root / "results" / "causal" / f"{world}_{scenario}_c2_sets.json")
    if sets:
        t = sets.get("truth")
        _put(out, "c2set_truth", t.get("value") if isinstance(t, dict) else t)
        for name, row in sets.get("variants", {}).items():
            _interval(out, f"c2set_{name}", row)

    for p in sorted((root / "results" / "mc").glob(f"{world}_*_m*.json")):
        sc = p.stem[len(world) + 1:].rsplit("_m", 1)[0]
        mc = _load(p)
        for k in ("machines", "reps", "heavy_reps"):
            _put(out, f"mc_{sc}_{k}", mc.get(k))
        errs = mc.get("errors")
        _put(out, f"mc_{sc}_errors", len(errs) if isinstance(errs, list) else errs)
        for row in mc.get("performance", []):
            key = f"mc_{sc}_{row['method'].lower()}"
            if row["estimand"].startswith("cell_"):
                key += "_" + row["estimand"]
            for f, short in MC_FIELDS.items():
                _put(out, f"{key}_{short}", row.get(f))
    return out


_BLOCK = re.compile(r"\[\[([a-z][a-z0-9_]*)\]\]")
_SIGN = {"+": ("more than additive", "mais que aditivo"), "-": ("less than additive", "menos que aditivo")}


def blocks(root: Path | str = ".", lang: str = "en", world: str = "world-v1", scenario: str = "a") -> dict:
    """Text pieces read from results/ (lists, not single numbers), one string per name."""
    from rotor.export import SENSOR_NAMES

    i = 0 if lang == "en" else 1
    out = {}
    pred = _load(Path(root) / "results" / "prediction" / f"{world}_{scenario}.json")
    if pred:
        lines = []
        for item in pred["interaction_recovery"]["true"]:
            *readings, sign = item.split(" x ")
            names = [SENSOR_NAMES[r][i] for r in readings]
            names = names[:1] + [n[0].lower() + n[1:] for n in names[1:]]
            joint = " and " if lang == "en" else " e "
            lines.append(f"- {', '.join(names[:-1])}{joint}{names[-1]}: {_SIGN[sign.strip('[]')][i]}")
        out["planted_pairs"] = "\n".join(lines)
    cut = ((_load(Path(root) / "results" / "causal" / f"{world}_{scenario}.json") or {})
           .get("etl_bias", {}).get("slice", {}).get("crops"))
    if cut:
        crops = list(yaml.safe_load((Path(root) / "configs" / "world.yaml").read_text(encoding="utf-8"))
                     ["base"]["crops"])
        out["etl_crops"] = _crop_sentence(cut, crops, lang)
    return out


CROP_NAMES = {"soy": ("soybeans", "a soja"), "corn": ("corn", "o milho")}
_EN_PLURAL = {"soy"}


def _crop_sentence(cut: list, crops: list, lang: str) -> str:
    """Which crops the data-quality slice cut, and which of the world's crops it left out."""
    en = lang == "en"
    inside = [c for c in crops if c in cut]
    outside = [c for c in crops if c not in cut]

    def names(cs):
        return (" and " if en else " e ").join(CROP_NAMES[c][0 if en else 1] for c in cs)

    if not outside:
        return f"The cut covers {names(inside)}." if en else f"O recorte cobre {names(inside)}."
    if en:
        verb = "were" if len(outside) > 1 or outside[0] in _EN_PLURAL else "was"
        return (f"The comparison of the careful and careless pipelines applies to {names(inside)} only; "
                f"{names(outside)} {verb} outside the cut.")
    verb = "ficaram" if len(outside) > 1 else "ficou"
    return (f"A comparação entre o pipeline cuidadoso e o descuidado vale só para {names(inside)}; "
            f"{names(outside)} {verb} fora do recorte.")


def render(template: str, root: Path | str = ".", lang: str = "en", extra: dict | None = None) -> str:
    """Put the text blocks in, then every number; a name missing from the results raises KeyError."""
    b = blocks(root, lang)

    def one(m):
        if m.group(1) not in b:
            raise KeyError(f"{m.group(1)} is not in the results")
        return b[m.group(1)].replace("{", "{{").replace("}", "}}")

    return fill(_BLOCK.sub(one, template), {**numbers(root), **(extra or {})}, lang)


def collected(text: str) -> int:
    """The count from pytest's '--collect-only -q' summary line ('104 tests collected' or '3/108 tests ...')."""
    m = re.search(r"(\d+)(?:/\d+)? tests? collected", text)
    if not m:
        raise ValueError("no pytest collection summary in the output")
    return int(m.group(1))


def count_tests(root: Path | str = ".") -> dict:
    """All tests and the slow ones, as pytest collects them."""
    def run(marker):
        r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                            "-m", marker], cwd=root, capture_output=True, text=True)
        return collected(r.stdout)
    return {"n_tests": run("slow or not slow"), "n_slow": run("slow")}


PAGE = "combine-harvester-failures.qmd"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write README.md, and with --pages the English and Portuguese case "
                                             "pages, from docs/templates/ and results/.")
    ap.add_argument("--root", default=".")
    ap.add_argument("--pages", help="site folder: writes portfolio/ and pt/portfolio/" + PAGE)
    a = ap.parse_args(argv)
    root = Path(a.root)
    templates = root / "docs" / "templates"
    counts = count_tests(root)
    targets = [("README.md.tmpl", "en", root / "README.md")]
    if a.pages:
        site = Path(a.pages)
        targets += [("page-en.qmd.tmpl", "en", site / "portfolio" / PAGE),
                    ("page-pt.qmd.tmpl", "pt", site / "pt" / "portfolio" / PAGE)]
    for name, lang, dest in targets:
        text = render((templates / name).read_text(encoding="utf-8"), root, lang, extra=counts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")
        print("wrote", dest)


if __name__ == "__main__":
    main()
