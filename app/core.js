/* The cab model that runs live on the page: the generator's own formulas (rotor/machine.py, rotor/sensors.py)
   with noise and wear switched off. tests/test_app.py checks every output against rotor/export.cab_point. */
(function (glob) {
  'use strict';
  function clip(x, lo, hi) { return Math.min(Math.max(x, lo), hi); }

  function capacityEff(cap, straw, green, axial, p) {
    var coef = axial ? p.moist_coef_axial : p.moist_coef_tangential;
    return cap * Math.exp(-coef * Math.max(straw - p.moist_ref, 0)) * (1 - p.green_coef * green);
  }

  function plugHazard(ratioNom, ratioEff, load, straw, green, rpmDev, axial, concaveDev, p) {
    var ratio, base;
    if (p.form === 'threshold') {
      ratio = ratioEff;
      base = (ratio < 0.95 ? 0.6 : (ratio < 1.15 ? 2.5 : 6.0)) * p.h0;
      base *= Math.min(1 + p.load_coef * load, 2.5);
      base *= (!axial && straw > p.tangential_wet_straw) ? p.tangential_wet_mult : 1;
    } else {
      ratio = ratioNom;
      var wetCoef = axial ? p.wet_coef_axial : p.wet_coef_tangential;
      var wet = clip(straw - p.wet_ref, 0, p.wet_span);
      base = p.h0 * Math.exp(p.ratio_coef * (ratio - p.ratio_ref) + wetCoef * wet + p.green_coef * green);
    }
    var combo = ratio > p.combo_ratio && straw > p.combo_straw && green > p.combo_green;
    var h = base * (combo ? p.combo_mult : 1);
    h *= Math.exp(-p.rpm_coef * rpmDev);
    return h * Math.exp(p.concave_wear_coef * 0 - p.concave_gap_coef * concaveDev);
  }

  // Readings and risks for one setting, held long enough for the rotor load to settle.
  function cab(par, crop, axial, straw, green, u, rpmDev, concaveDev) {
    var c = par.crops[crop], kgm2 = c.yield_sc_ha * 60 / 10000;
    var speed = clip(u * c.cap_kgs / (c.width_m * kgm2 * c.mog_ratio) * 3.6, par.speed_kmh[0], par.speed_kmh[1]);
    var feed = speed / 3.6 * c.width_m * kgm2 * c.mog_ratio * 1.0;
    var capE = capacityEff(c.cap_kgs, straw, green, axial, par.capacity);
    var ratio = feed / capE, ratioNom = feed / c.cap_kgs;
    var load = Math.max(ratio - par.load.thresh, 0) / (1 - par.load.decay);
    var h = plugHazard(ratioNom, ratio, load, straw, green, rpmDev, axial, concaveDev, par.plug);
    var s = par.sensors, l = par.loss;
    var lossPct = l.base_pct + l.curve_pct * Math.exp(l.curve_k * (ratio - 1)) * Math.exp(-l.rpm_coef * rpmDev);
    var pressure = c.p_ref * (0.3 + 0.7 * ratio) * (1 + s.pressure_load_coef * load) *
      (1 + s.pressure_wet_coef * Math.max(straw - 15, 0)) * (1 + s.pressure_wear_coef * 0);
    var slip = Math.max(s.slip_base + s.slip_ratio_coef * Math.max(ratio - 0.9, 0) + s.slip_load_coef * load + 0, 0);
    return { speed: speed, ratio: ratio, ratio_nom: ratioNom, load: load, pressure: pressure, slip: slip,
      hazard: h, risk30: -Math.expm1(-3 * h), loss_pct: lossPct, loss_sc_ha: lossPct / 100 * c.yield_sc_ha,
      area_ha_h: speed * c.width_m / 10 * 1 };
  }

  function plugRisk(par, crop, axial, straw, green, u, rpmDev, concaveDev) {
    return cab(par, crop, axial, straw, green, u, rpmDev, concaveDev).risk30;
  }
  function lossRate(par, crop, axial, straw, green, u, rpmDev, concaveDev) {
    return cab(par, crop, axial, straw, green, u, rpmDev, concaveDev).loss_sc_ha;
  }
  function areaRate(par, crop, axial, straw, green, u, rpmDev, concaveDev) {
    return cab(par, crop, axial, straw, green, u, rpmDev, concaveDev).area_ha_h;
  }
  // A slider value on its grid: inside the edges and on a step; anything not finite goes to the low edge.
  function clampToGrid(grid, axis, x) {
    var g = grid[axis], lo = g[0], hi = g[1], step = g[2];
    if (typeof x !== 'number' || !isFinite(x)) return lo;
    var v = lo + Math.round((clip(x, lo, hi) - lo) / step) * step;
    return Number(Math.min(v, hi).toFixed(10));
  }

  var api = { cab: cab, plugRisk: plugRisk, lossRate: lossRate, areaRate: areaRate, clampToGrid: clampToGrid };
  glob.CHF = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
