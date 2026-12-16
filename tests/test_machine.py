import numpy as np

from rotor.machine import plug_hazard
from tests.conftest import base_cfg


def _h(p, ratio_nom, straw, green, axial=True, ratio_eff=None, load=0.0):
    ratio_eff = ratio_nom if ratio_eff is None else ratio_eff
    return plug_hazard(np.array([ratio_nom]), np.array([ratio_eff]), np.array([load]), np.array([straw]),
                       np.array([green]), np.array([0.0]), np.array([axial]), np.array([0.0]), p)[0]


def test_feed_effect_on_plug_risk_is_the_same_in_dry_and_wet_straw():
    """Scenario a keeps the true risk inside the form of the models: log risk additive in feed and wetness."""
    p = base_cfg("a").params["plug"]
    for axial in (True, False):
        effects = [np.log(_h(p, 0.9, s, g, axial) / _h(p, 0.7, s, g, axial))
                   for s, g in ((12.0, 0.0), (20.0, 0.1), (26.0, 0.15), (40.0, 0.15))]
        assert np.allclose(effects, effects[0])


def test_scenario_a_risk_ignores_hidden_effective_capacity_and_built_up_load():
    p = base_cfg("a").params["plug"]
    assert _h(p, 0.8, 18.0, 0.1, ratio_eff=1.6, load=0.8) == _h(p, 0.8, 18.0, 0.1, ratio_eff=0.8, load=0.0)


def test_wet_straw_adds_risk_up_to_a_bound():
    p = base_cfg("a").params["plug"]
    top = p["wet_ref"] + p["wet_span"]
    assert _h(p, 0.8, 20.0, 0.0) > _h(p, 0.8, 15.0, 0.0)
    assert _h(p, 0.8, top + 25.0, 0.0) == _h(p, 0.8, top, 0.0)


def test_tangential_cylinder_is_more_sensitive_to_wet_straw():
    p = base_cfg("a").params["plug"]
    axial = _h(p, 0.8, 25.0, 0.0, True) / _h(p, 0.8, 15.0, 0.0, True)
    tang = _h(p, 0.8, 25.0, 0.0, False) / _h(p, 0.8, 15.0, 0.0, False)
    assert tang > axial > 1.0


def test_scenario_e_risk_follows_effective_capacity_steps():
    """Scenario e moves the risk outside the form: steps in the feed over effective capacity, saturating load."""
    p = base_cfg("e").params["plug"]
    assert _h(p, 0.8, 18.0, 0.0, ratio_eff=1.2) > _h(p, 0.8, 18.0, 0.0, ratio_eff=0.9)
    assert _h(p, 0.8, 18.0, 0.0, ratio_eff=0.9, load=0.5) > _h(p, 0.8, 18.0, 0.0, ratio_eff=0.9)


def test_worn_concave_and_tight_gap_raise_plug_risk():
    p = base_cfg("a").params["plug"]
    args = (np.array([0.8]), np.array([0.8]), np.array([0.0]), np.array([18.0]), np.array([0.0]),
            np.array([0.0]), np.array([True]), np.array([0.0]), p)
    new = plug_hazard(*args)[0]
    assert plug_hazard(*args, concave_wear=np.array([1.0]))[0] > 1.2 * new
    assert plug_hazard(*args, concave_dev=np.array([-4.0]))[0] > 1.05 * new
