import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rotor.export import cab_params, cab_point, sample_csv, strict_json
from rotor.world import HIDDEN_DAYS, HIDDEN_EVENTS, HIDDEN_MACHINES, HIDDEN_WINDOWS, load_config

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "app" / "core.js"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def _node(script: str) -> str:
    out = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_strict_json_nan_to_null():
    s = strict_json({"a": float("nan"), "b": [1.0, float("inf"), np.float32(2.5)], "c": np.int64(3),
                     "d": pd.DataFrame({"x": [1.0, np.nan]})})
    back = json.loads(s)
    assert back == {"a": None, "b": [1.0, None, 2.5], "c": 3, "d": [{"x": 1.0}, {"x": None}]}
    assert "NaN" not in s and "Infinity" not in s


def test_no_hidden_columns_in_export(tmp_path):
    cfg = load_config(ROOT / "configs" / "world.yaml", "a")
    path = sample_csv(cfg, tmp_path / "sample.csv", n_machines=3, seasons=("2023/24",))
    cols = set(pd.read_csv(path, nrows=5).columns)
    hidden = set(HIDDEN_WINDOWS) | set(HIDDEN_MACHINES) | set(HIDDEN_EVENTS) | set(HIDDEN_DAYS)
    assert not cols & hidden
    assert not [c for c in cols if c.startswith("haz_")]
    assert pd.read_csv(path).machine_id.nunique() == 3


@needs_node
def test_core_js_loads_as_browser_script():
    script = (f"const vm=require('vm');const fs=require('fs');const ctx={{window:{{}}}};ctx.globalThis=ctx;"
              f"vm.createContext(ctx);vm.runInContext(fs.readFileSync({json.dumps(str(CORE))},'utf8'),ctx);"
              "const C=ctx.window.CHF;console.log(['plugRisk','lossRate','areaRate','clampToGrid','cab']"
              ".every(k=>typeof C[k]==='function'))")
    assert _node(script).strip() == "true"


def _points(par, n=300, seed=7):
    rng = np.random.default_rng(seed)
    g = par["grid"]
    pts = []
    for _ in range(n):
        pts.append({"crop": ["soy", "corn"][rng.integers(2)], "axial": bool(rng.integers(2)),
                    "straw": float(rng.uniform(*g["straw"][:2])), "green": float(rng.uniform(*g["green"][:2])),
                    "u": float(rng.uniform(*g["u"][:2])), "rpm_dev": float(rng.uniform(*g["rpm_dev"][:2])),
                    "concave_dev": float(rng.uniform(*g["concave_dev"][:2]))})
    return pts


@needs_node
def test_js_plugrisk_matches_python():
    par = cab_params(load_config(ROOT / "configs" / "world.yaml", "a"))
    pts = _points(par)
    py = [cab_point(par, **p) for p in pts]
    script = (f"const C=require({json.dumps(str(CORE))});const par={strict_json(par)};"
              f"const pts={json.dumps(pts)};"
              "console.log(JSON.stringify(pts.map(p=>C.cab(par,p.crop,p.axial,p.straw,p.green,p.u,p.rpm_dev,"
              "p.concave_dev))))")
    js = json.loads(_node(script))
    for a, b in zip(py, js):
        for k in ("risk30", "loss_sc_ha", "area_ha_h", "pressure", "slip", "ratio", "speed"):
            assert abs(a[k] - b[k]) < 1e-9, (k, a[k], b[k])
    assert max(p["risk30"] for p in py) > 10 * min(p["risk30"] for p in py)


@needs_node
def test_clamp_to_grid_edges():
    par = cab_params(load_config(ROOT / "configs" / "world.yaml", "a"))
    lo, hi, step = par["grid"]["u"]
    script = (f"const C=require({json.dumps(str(CORE))});const g={strict_json(par['grid'])};"
              f"console.log(JSON.stringify([C.clampToGrid(g,'u',{lo - 1}),C.clampToGrid(g,'u',{hi + 1}),"
              f"C.clampToGrid(g,'u',NaN),C.clampToGrid(g,'u',{lo + 0.6 * step}),C.clampToGrid(g,'u',{hi})]))")
    got = json.loads(_node(script))
    assert got[0] == pytest.approx(lo) and got[1] == pytest.approx(hi) and got[2] == pytest.approx(lo)
    assert got[3] == pytest.approx(lo + step) and got[4] == pytest.approx(hi)
    assert all(math.isfinite(x) for x in got)


def test_e1_section_joins_truth_and_estimate_on_unordered_pairs():
    from rotor.export import e1_section
    truth = [{"horizon": "plug_30min", "pair": "a x b", "reri": 0.4, "mult_excess": 1.3, "mcse": 0.01},
             {"horizon": "fail_50h", "pair": "a x b", "reri": 9.0, "mult_excess": 9.0, "mcse": 0.01},
             {"horizon": "plug_30min", "pair": "a x c", "reri": -0.1, "mult_excess": 0.8, "mcse": 0.01}]
    est = [{"pair": "b x a", "product_coef": math.log(1.5), "product_z": 3.0, "reri": 0.5, "reri_se": 0.1}]
    sec = e1_section(truth, est, ["a x b x [+]"])
    assert sec["sensors"] == ["a", "b", "c"]
    (p,) = [p for p in sec["pairs"] if {p["a"], p["b"]} == {"a", "b"}]
    assert p["truth_reri"] == 0.4 and p["truth_mult"] == 1.3 and p["est_reri"] == 0.5
    assert p["est_mult"] == pytest.approx(1.5) and p["planted"]
    (q,) = [p for p in sec["pairs"] if {p["a"], p["b"]} == {"a", "c"}]
    assert q["est_reri"] is None and not q["planted"]
    assert set(sec["names"]["a"]) == {"en", "pt"}


def test_decisions_section_reads_contrasts_and_rules():
    from rotor.export import decisions_section
    e2 = [{"contrast": "throughput_0.9_vs_0.7", "outcome": o, "value": v, "mcse": 0.01}
          for o, v in [("downtime_per_100h", 1.8), ("loss_sc_ha", 0.26), ("area_ha_h", 1.6), ("ha_equiv", 680.0),
                       ("plugs_per_100h", 2.0), ("p_fail_season_belt", 0.001)]]
    e4 = {"rule": "if x <= 0: push else steady", "value": {"ha_equiv": 4443.0},
          "constant_values": {"push": 4382.0, "steady": 3657.0, "careful": 3241.0}, "mcse": 2.7}
    policy = {"rule": "if y <= 1: push else careful", "value": {"ha_equiv": 4400.0}}
    sec = decisions_section(e2, e4, policy)
    (iv,) = sec["interventions"]
    assert iv["key"] == "throughput_0.9_vs_0.7" and iv["loss_sc_ha"] == 0.26 and iv["ha_equiv"] == 680.0
    assert set(iv["label"]) == {"en", "pt"}
    kinds = [(r["kind"], r["ha_equiv"]) for r in sec["rules"]]
    assert kinds == [("constant", 4382.0), ("constant", 3657.0), ("constant", 3241.0), ("oracle", 4443.0),
                     ("estimated", 4400.0)]
    assert decisions_section(e2, e4, None)["rules"][-1]["kind"] == "oracle"


def test_methods_section_keeps_bias_coverage_and_their_errors():
    from rotor.export import methods_section
    mc = [{"scenario": "a", "machines": 100, "reps": 50, "heavy_reps": 20, "performance": [
        {"scenario": "a", "method": "C2", "estimand": "throughput", "n": 50, "truth": 2.0, "bias": -0.2,
         "mcse_bias": 0.02, "coverage": 0.6, "mcse_coverage": 0.07, "rmse": 0.3},
        {"scenario": "a", "method": "C1", "estimand": "throughput", "n": 50, "truth": 2.0, "bias": -1.0,
         "mcse_bias": 0.02, "coverage": float("nan"), "mcse_coverage": float("nan"), "rmse": 1.0}]},
          {"scenario": "f", "machines": 40, "reps": 50, "heavy_reps": 20, "performance": []}]
    sec = methods_section(mc)
    assert sec["scenarios"] == ["a", "f"] and sec["machines"] == 100 and sec["machines_f"] == 40
    assert [r["method"] for r in sec["rows"]] == ["C1", "C2"]
    assert sec["rows"][1]["coverage"] == 0.6 and sec["rows"][1]["mcse_bias"] == 0.02
    assert math.isnan(sec["rows"][0]["coverage"])
    assert set(sec["labels"]["a"]) == {"en", "pt"}


def test_quality_section_from_careful_and_careless_runs():
    from rotor.export import quality_section
    etl = {"careful": {"windows": 900, "C2": {"value": 1.5}, "C4": {"value": 1.9}, "C5": {"value": 2.0}},
           "careless": {"windows": 1000, "C2": {"value": 1.1}, "C4": {"value": 1.0}, "C5": {"value": 1.7}},
           "slice": {"machines": 30, "days": 20, "defect_rate": 0.05}}
    sec = quality_section(etl)
    assert [r["method"] for r in sec["rows"]] == ["C2", "C4", "C5"]
    assert sec["rows"][0]["diff"] == pytest.approx(-0.4) and sec["windows"] == {"careful": 900, "careless": 1000}
    assert quality_section(None) == {"rows": []}


def test_sample_keeps_one_copy_of_each_column(tmp_path):
    cfg = load_config(ROOT / "configs" / "world.yaml", "a")
    path = sample_csv(cfg, tmp_path / "sample.csv", n_machines=2, seasons=("2023/24",))
    cols = list(pd.read_csv(path, nrows=2).columns)
    assert not [c for c in cols if c.endswith("_machine")]
    assert len(cols) == len(set(cols))


def test_app_text_has_no_dashes():
    for name in ("core.js", "sim.js", "sim.css"):
        text = (ROOT / "app" / name).read_text(encoding="utf-8")
        assert "—" not in text and "–" not in text, name


_SIM_HARNESS = r"""
const vm = require('vm'), fs = require('fs');
function fake(tag) {
  const t = { tagName: tag, children: [], style: {}, attrs: {},
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    get firstChild() { return this.children[0] || null; }, get lastChild() { return this.children[this.children.length - 1] || null; } };
  return new Proxy(t, { get(o, k) { return k in o ? o[k] : (typeof k === 'string' ? function () { return fake('x'); } : undefined); } });
}
const root = fake('div'); root.setAttribute('data-src', 'data.json');
const cfgs = [];
function Chart(c, cfg) { cfgs.push(cfg); this.data = cfg.data; this.options = cfg.options; }
Chart.prototype.update = function () {}; Chart.prototype.destroy = function () {};
const data = JSON.parse(fs.readFileSync(APP + '/data.json', 'utf8'));
MUTATE(data);
const ctx = { console, URL, setTimeout, Promise, Number, Math, JSON, Array, Object, String, isFinite,
  location: { search: '', href: 'http://localhost/page.html' },
  document: { documentElement: { lang: LANG }, getElementById: () => root, createElement: fake },
  fetch: () => Promise.resolve({ ok: true, json: () => data }) };
ctx.window = ctx; ctx.window.Chart = Chart; ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(APP + '/core.js', 'utf8'), ctx);
vm.runInContext(fs.readFileSync(APP + '/sim.js', 'utf8'), ctx);
function texts(n, acc) {
  ['innerHTML', 'textContent'].forEach(k => { const v = n[k]; if (typeof v === 'string' && v) acc.push(v); });
  (n.children || []).forEach(c => texts(c, acc)); return acc;
}
setTimeout(() => {
  root.children[0].children.forEach(b => b.onclick());
  console.log(JSON.stringify({ locs: cfgs.map(c => (c.options || {}).locale || null), text: texts(root, []).join('\n') }));
}, 50);
"""


def _run_app(lang: str, mutate: str = "() => {}") -> dict:
    script = (f"const APP={json.dumps(str(ROOT / 'app'))};const LANG={json.dumps(lang)};const MUTATE={mutate};"
              + _SIM_HARNESS)
    return json.loads(_node(script))


OUTSIDE = {"en": "outside the simulated range", "pt-BR": "fora da faixa simulada"}


@needs_node
@pytest.mark.parametrize("lang,loc", [("en", "en-US"), ("pt-BR", "pt-BR")])
def test_charts_format_numbers_in_page_language(lang, loc):
    locs = _run_app(lang)["locs"]
    assert locs, "no chart was built"
    assert set(locs) == {loc}


@needs_node
@pytest.mark.parametrize("lang", ["en", "pt-BR"])
def test_cab_shows_numbers_and_no_range_warning_on_the_shipped_data(lang):
    text = _run_app(lang)["text"]
    assert OUTSIDE[lang] not in text
    assert "NaN" not in text and "undefined" not in text


@needs_node
@pytest.mark.parametrize("lang", ["en", "pt-BR"])
def test_cab_warns_when_the_typical_straw_of_the_hour_leaves_the_grid(lang):
    # Review Focus 5: the hour suggests a straw moisture above the slider's top; the slider stops at the edge
    # and the page says so instead of showing the edge as if it were the hour's value.
    mutate = "(d) => { d.cab.crops.soy.straw_by_hour[d.cab.hours.indexOf(10)] = d.cab.grid.straw[1] + 5; }"
    text = _run_app(lang, mutate)["text"]
    assert OUTSIDE[lang] in text
    assert "NaN" not in text


@needs_node
@pytest.mark.parametrize("lang", ["en", "pt-BR"])
def test_cab_cards_say_outside_range_instead_of_a_non_finite_number(lang):
    text = _run_app(lang, "(d) => { d.cab.crops.soy.yield_sc_ha = NaN; }")["text"]
    assert OUTSIDE[lang] in text
    assert "NaN" not in text
    na = "n/d" if lang.startswith("pt") else "n/a"  # tables on other tabs use it for results not run
    assert text.count(na) == _run_app(lang)["text"].count(na)
