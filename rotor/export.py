"""Export for the browser app: the cab model (the generator's own functions with noise and wear switched off),
the E1 heatmaps, the decision frontiers, the Monte Carlo tables, the data-quality report and a CSV sample."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import crop as C
from . import machine as M
from . import sensors as SN

CAB_CLASS = 1                       # the second power class (11 kg/s), the most common one
CAB_HOURS = list(range(6, 22))
SENSOR_KEYS = ("pressure_wet_coef", "pressure_load_coef", "pressure_wear_coef", "slip_base", "slip_ratio_coef", "slip_load_coef")


def _clean(o):
    if isinstance(o, pd.DataFrame):
        return [_clean(r) for r in o.to_dict(orient="records")]
    if isinstance(o, pd.Series):
        return _clean(o.to_list())
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def strict_json(obj) -> str:
    """JSON a browser can parse: NaN and infinity become null, and anything else non-finite is refused."""
    return json.dumps(_clean(obj), allow_nan=False, separators=(",", ":"))


def _typical_weather(cfg, root: Path) -> dict:
    """Median dry-day weather inside each crop's harvest windows, over the four municipalities."""
    wx = pd.read_csv(root / "public" / "weather_daily.csv", parse_dates=["date"])
    cal = yaml.safe_load((root / "configs" / "calendar.yaml").read_text(encoding="utf-8"))["harvest"]
    md = wx.date.dt.strftime("%m-%d")
    out = {}
    for crop in ("soy", "corn"):
        keep = np.zeros(len(wx), bool)
        for muni, crops in cal.items():
            if not isinstance(crops, dict) or crop not in crops:
                continue
            for lo, hi in crops[crop]:
                keep |= (wx.muni == muni).to_numpy() & (md >= lo).to_numpy() & (md <= hi).to_numpy()
        dry = wx[keep & (wx.rain_mm < 1.0).to_numpy()]
        out[crop] = {k: float(dry[k].median()) for k in ("tmax", "tmin", "rh", "wind")}
    return out


def cab_params(cfg, root: Path | None = None) -> dict:
    """Everything the cab needs: generator parameters, a typical machine per crop and the slider grid."""
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    P = cfg.params if hasattr(cfg, "params") else cfg.p
    pc = P["power_class"]
    wx = _typical_weather(cfg, root)
    crops = {}
    for crop in ("soy", "corn"):
        cp = P["crops"][crop]
        w = wx[crop]
        straw = C.expected_straw(np.asarray(CAB_HOURS, float), w["rh"], w["tmax"], w["tmin"], 0.0, 0.0, w["wind"],
                                 P["straw"])
        crops[crop] = {"cap_kgs": pc["cap_kgs"][CAB_CLASS], "width_m": pc[f"width_{crop}_m"][CAB_CLASS],
                       "yield_sc_ha": float(np.mean(cp["yield_sc_ha"])), "mog_ratio": cp["mog_ratio"],
                       "rpm_rec": cp["rpm_rec"], "concave_rec": cp["concave_rec"], "p_ref": cp["p_ref"],
                       "weather": w, "straw_by_hour": [float(s) for s in straw]}
    return {"plug": {k: v for k, v in P["plug"].items() if not isinstance(v, list)},
            "loss": dict(P["loss"]), "capacity": dict(P["capacity"]), "load": dict(P["load"]),
            "sensors": {k: P["sensors"][k] for k in SENSOR_KEYS}, "speed_kmh": list(P["speed_kmh"]),
            "crops": crops, "hours": CAB_HOURS,
            "grid": {"straw": [10.0, 35.0, 0.5], "green": [0.0, 0.6, 0.05], "u": [0.5, 1.1, 0.01],
                     "rpm_dev": [-150.0, 150.0, 10.0], "concave_dev": [-10.0, 10.0, 1.0],
                     "hour": [CAB_HOURS[0], CAB_HOURS[-1], 1]}}


def cab_point(par: dict, crop: str, axial: bool, straw: float, green: float, u: float, rpm_dev: float,
              concave_dev: float) -> dict:
    """The cab readings and risks for one setting, held long enough for the rotor load to settle."""
    c = par["crops"][crop]
    ax = np.asarray(bool(axial))
    speed = float(M.speed_for_target(u, c["cap_kgs"], c["width_m"], c["yield_sc_ha"], c["mog_ratio"],
                                     par["speed_kmh"]))
    feed = float(M.mog_feed(speed, c["width_m"], c["yield_sc_ha"], c["mog_ratio"], 1.0))
    cap_e = float(M.capacity_eff(c["cap_kgs"], straw, green, ax, par["capacity"]))
    ratio, ratio_nom = feed / cap_e, feed / c["cap_kgs"]
    lp = par["load"]
    load = max(ratio - lp["thresh"], 0.0) / (1.0 - lp["decay"])       # settled: load = next_load(load)
    h = float(M.plug_hazard(np.asarray(ratio_nom), np.asarray(ratio), np.asarray(load), np.asarray(straw),
                            np.asarray(green), np.asarray(rpm_dev), ax, 0.0, par["plug"],
                            concave_dev=concave_dev))
    sp = dict(par["sensors"], pressure_sd=0.0, slip_sd=0.0)
    loss = float(M.loss_pct(ratio, rpm_dev, par["loss"]))
    return {"speed": speed, "ratio": ratio, "ratio_nom": ratio_nom, "load": load,
            "pressure": float(SN.rotor_pressure(ratio, load, straw, c["p_ref"], 0.0, sp)),
            "slip": float(SN.belt_slip(ratio, load, 0.0, sp)),
            "hazard": h, "risk30": float(-np.expm1(-3.0 * h)),
            "loss_pct": loss, "loss_sc_ha": loss / 100.0 * c["yield_sc_ha"],
            "area_ha_h": float(M.area_ha(speed, c["width_m"], 1.0))}


def sample_csv(cfg, path: Path, n_machines: int = 20, seasons=None, seed: int = 90_000) -> Path:
    """Observed windows of a small fleet (nothing hidden), for download."""
    from .world import simulate
    obs = simulate(cfg, seed, None, n_machines, seasons).observed()
    extra = ["machine_id"] + [c for c in obs.machines.columns if c not in obs.windows.columns]
    w = obs.windows.merge(obs.machines[extra], on="machine_id", how="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gz = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None      # fixed mtime: same bytes each run
    w.to_csv(path, index=False, float_format="%.4g", compression=gz)
    return path


# ---------------------------------------------------------------- page sections from results/

SENSOR_NAMES = {
    "belt_slip": ("Belt slip", "Patinação da correia"),
    "coolant_c": ("Coolant temperature", "Temperatura do arrefecimento"),
    "engine_rpm": ("Engine speed", "Rotação do motor"),
    "fan_rpm": ("Cleaning fan speed", "Rotação do ventilador"),
    "grain_moisture": ("Grain moisture", "Umidade do grão"),
    "green_stem>0.2": ("Green stem above 0.2", "Haste verde acima de 0,2"),
    "oil_kpa": ("Oil pressure", "Pressão do óleo"),
    "rotor_pressure": ("Rotor pressure", "Pressão do rotor"),
    "screen_clog": ("Radiator screen clogging", "Tela do radiador entupida"),
    "sieve_mm": ("Sieve opening", "Abertura da peneira"),
    "straw_moisture>22": ("Straw moisture above 22%", "Umidade da palha acima de 22%"),
    "throughput_ratio": ("Feed (share of capacity)", "Alimentação (fração da capacidade)"),
    "throughput_ratio>0.9": ("Feed above 0.9", "Alimentação acima de 0,9"),
}
CONTRAST_NAMES = {
    "throughput_0.9_vs_0.7": ("Feed at 90% instead of 70% of capacity",
                              "Alimentação em 90% em vez de 70% da capacidade"),
    "wait_dew_vs_start_8h": ("Wait for the straw to dry instead of starting at 8 h",
                             "Esperar a palha secar em vez de começar às 8h"),
    "blow_4h_vs_10h": ("Blow the radiator screen every 4 h instead of every 10 h",
                       "Limpar a tela do radiador a cada 4 h em vez de a cada 10 h"),
    "auto_on_vs_off": ("Automatic feed control on instead of off",
                       "Controle automático de alimentação ligado em vez de desligado"),
    "review_full_vs_partial": ("Full pre-season review instead of a partial one",
                               "Revisão de pré-safra completa em vez de parcial"),
    "rotor_rpm_high_vs_low": ("Rotor 100 rpm above the recommended speed instead of 100 rpm below",
                              "Rotor 100 rpm acima da rotação recomendada em vez de 100 rpm abaixo"),
    "joint_vs_observed": ("Wait for dry straw, steady feed at 80% and automatic control, against what operators did",
                          "Esperar a palha secar, alimentação fixa em 80% e controle automático, contra o que os "
                          "operadores fizeram"),
    "reduce_on_pressure_vs_observed": ("Cut the feed when rotor pressure climbs, against what operators did",
                                       "Reduzir a alimentação quando a pressão do rotor sobe, contra o que os "
                                       "operadores fizeram"),
}
ACTION_NAMES = {"push": ("Always push", "Sempre acelerar"), "steady": ("Always steady", "Sempre constante"),
                "careful": ("Always careful", "Sempre com cuidado")}
SCENARIO_NAMES = {
    "a": ("a: base world", "a: mundo base"),
    "b": ("b: operator skill drives plugging", "b: habilidade do operador pesa no embuchamento"),
    "c": ("c: automation dominant, little overlap", "c: automação dominante, pouca sobreposição"),
    "d": ("d: telemetry lost on wet low ground", "d: telemetria perdida em baixada úmida"),
    "e": ("e: plugging with a threshold", "e: embuchamento com limiar"),
    "f": ("f: small fleet", "f: frota pequena"),
    "fire": ("fire: fires switched on", "fire: incêndios ligados"),
}
INTERVENTION_OUTCOMES = ("plugs_per_100h", "downtime_per_100h", "loss_sc_ha", "area_ha_h", "ha_equiv")


def _label(table: dict, key: str) -> dict:
    en, pt = table.get(key, (key, key))
    return {"en": en, "pt": pt}


def _pair_key(pair: str) -> frozenset:
    return frozenset(s.strip() for s in pair.split(" x ")[:2])


def e1_section(truth: list[dict], est: list[dict], true_list: list[str], horizon: str = "plug_30min") -> dict:
    """Interaction heatmap on both scales: the truth from interventions in the generator, the estimate from the
    discrete hazard (RERI, and the exponentiated product term as the multiplicative scale)."""
    by_est = {_pair_key(p["pair"]): p for p in est}
    planted = {_pair_key(s) for s in true_list}
    pairs = []
    for t in truth:
        if t.get("horizon") != horizon:
            continue
        a, b = (s.strip() for s in t["pair"].split(" x ")[:2])
        e = by_est.get(frozenset((a, b)))
        pairs.append({"a": a, "b": b, "truth_reri": t["reri"], "truth_mult": t["mult_excess"],
                      "truth_mcse": t.get("mcse"),
                      "est_reri": e["reri"] if e else None, "est_reri_se": e.get("reri_se") if e else None,
                      "est_mult": float(np.exp(e["product_coef"])) if e else None,
                      "planted": frozenset((a, b)) in planted})
    sensors = sorted({s for p in pairs for s in (p["a"], p["b"])})
    return {"horizon": horizon, "sensors": sensors, "names": {s: _label(SENSOR_NAMES, s) for s in sensors},
            "pairs": pairs}


def decisions_section(e2: list[dict], e4: dict, policy: dict | None) -> dict:
    """Effects of each intervention (truth, E2) and the season value of each operation rule (E4): fixed actions,
    the best depth-2 rule and the rule estimated from observed data, the last two valued in the generator."""
    rows = {}
    for r in e2:
        if r["outcome"] in INTERVENTION_OUTCOMES:
            rows.setdefault(r["contrast"], {})[r["outcome"]] = r["value"]
            if r["outcome"] == "ha_equiv":
                rows[r["contrast"]]["mcse_ha_equiv"] = r.get("mcse")
    interventions = [{"key": k, "label": _label(CONTRAST_NAMES, k), **v} for k, v in rows.items()]
    rules = [{"key": k, "kind": "constant", "label": _label(ACTION_NAMES, k), "ha_equiv": v}
             for k, v in e4["constant_values"].items()]
    oracle = e4["value"]["ha_equiv"] if isinstance(e4["value"], dict) else e4["value"]
    rules.append({"key": "oracle", "kind": "oracle", "rule": e4["rule"], "ha_equiv": oracle, "mcse": e4.get("mcse"),
                  "label": {"en": "Best depth-2 rule (truth)", "pt": "Melhor regra de dois níveis (gabarito)"}})
    if policy:
        rules.append({"key": "estimated", "kind": "estimated", "rule": policy["rule"],
                      "ha_equiv": policy["value"]["ha_equiv"],
                      "label": {"en": "Rule estimated from data (DR tree)",
                                "pt": "Regra estimada dos dados (árvore DR)"}})
    return {"interventions": interventions, "rules": rules}


def methods_section(mc: list[dict]) -> dict:
    """Monte Carlo performance per scenario, method and estimand, with the Monte Carlo error of each measure."""
    keep = ("scenario", "method", "estimand", "n", "truth", "bias", "mcse_bias", "coverage", "mcse_coverage",
            "rmse", "width")
    rows = [{k: r.get(k) for k in keep} for f in mc for r in f.get("performance", [])]
    def rank(e):                                    # the headline contrast first, its cells, then the review
        return 0 if e == "throughput" else 1 if str(e).startswith("cell_") else 2 if e == "review" else 3
    rows.sort(key=lambda r: (r["scenario"], rank(r["estimand"]), str(r["estimand"]), r["method"]))
    scen = [f["scenario"] for f in mc]
    main = [f for f in mc if f["scenario"] != "f"]
    small = [f for f in mc if f["scenario"] == "f"]
    return {"scenarios": scen, "labels": {s: _label(SCENARIO_NAMES, s) for s in scen},
            "machines": main[0]["machines"] if main else None,
            "machines_f": small[0]["machines"] if small else None,
            "reps": max((f["reps"] for f in mc), default=None),
            "heavy_reps": max((f["heavy_reps"] for f in mc), default=None), "rows": rows}


def quality_section(etl: dict | None) -> dict:
    """The same fleet slice estimated after the careful ETL and after the careless one."""
    if not etl:
        return {"rows": []}
    rows = [{"method": m, "careful": etl["careful"][m]["value"], "careless": etl["careless"][m]["value"],
             "diff": etl["careless"][m]["value"] - etl["careful"][m]["value"]} for m in ("C2", "C4", "C5")]
    return {"rows": rows, "windows": {k: etl[k]["windows"] for k in ("careful", "careless")},
            "slice": etl.get("slice")}
