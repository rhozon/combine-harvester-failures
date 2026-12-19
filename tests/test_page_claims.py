"""The page's words that are not numbers ("about half", "nothing false", "less than half", what each rule does)
checked against the shipped results, so a rerun that changes them fails here instead of leaving the text wrong."""
import re
from pathlib import Path

import pytest

from scripts.page_numbers import numbers

ROOT = Path(__file__).resolve().parents[1]
TMPL = ROOT / "docs" / "templates"


@pytest.fixture(scope="module")
def nums():
    return numbers(ROOT)


def _text(name):
    return re.sub(r"\s+", " ", (TMPL / name).read_text(encoding="utf-8"))


def _rule(s):
    """A depth-two rule as the results write it: 'if f <= t: (g <= u ? a : b) else: (h <= v ? c : d)'."""
    m = re.fullmatch(r"if (\w+) <= ([\d.]+): \((\w+) <= ([\d.]+) \? (\w+) : (\w+)\) "
                     r"else: \((\w+) <= ([\d.]+) \? (\w+) : (\w+)\)", s)
    assert m, s
    f, t, g, u, a, b, h, v, c, d = m.groups()

    def act(x):
        if x[f] <= float(t):
            return a if x[g] <= float(u) else b
        return c if x[h] <= float(v) else d
    return act


DRY, WET = 10.0, 20.0                       # straw moisture at 10 h, below and above every threshold in the rules


def _cases(straw):
    return [{"straw_10h": straw, "rain_forecast": r, "power_class": pc} for r in (0.0, 1.0) for pc in (0.0, 1.0, 2.0, 3.0)]


def test_reri_finds_about_half_of_the_true_pairs_and_nothing_false(nums):
    assert "finds about half of them and reports nothing false" in _text("page-en.qmd.tmpl")
    assert "acha cerca de metade delas e não aponta nenhuma falsa" in _text("page-pt.qmd.tmpl")
    assert nums["rec_reri_tp"] == nums["rec_reri_n"]
    assert 0.4 <= nums["rec_reri_tp"] / nums["n_true_pairs"] <= 0.6


def test_every_reading_as_a_control_gets_less_than_half_the_effect(nums):
    assert "Every reading as a control** gets less than half the effect" in _text("page-en.qmd.tmpl")
    assert "Todas as leituras como controle** pega menos da metade do efeito" in _text("page-pt.qmd.tmpl")
    assert nums["c1_value"] < 0.5 * nums["truth_thr"]


def test_rules_do_what_the_page_says():
    import json
    best = _rule(json.loads((ROOT / "results/truth/world-v1/e4_a.json").read_text(encoding="utf-8"))["rule"])
    learned = _rule(json.loads((ROOT / "results/causal/world-v1_a.json").read_text(encoding="utf-8"))["policy"]["rule"])
    en, pt = _text("page-en.qmd.tmpl"), _text("page-pt.qmd.tmpl")
    assert ("The best rule eases off when the straw is dry in the morning and pushes when it is wet; the learned rule "
            "pushes on dry straw and, on wet straw, eases off unless rain is forecast.") in en
    assert "a regra aprendida acelera com a palha seca" in pt
    assert {best(x) for x in _cases(DRY)} <= {"steady", "careful"}
    assert {best(x) for x in _cases(WET)} == {"push"}
    assert {learned(x) for x in _cases(DRY)} == {"push"}
    assert {learned(x) for x in _cases(WET) if x["rain_forecast"] == 0.0} <= {"steady", "careful"}
    assert {learned(x) for x in _cases(WET) if x["rain_forecast"] == 1.0} == {"push"}


def test_learned_rule_does_worse_than_pushing_every_day(nums):
    assert "does worse than pushing every day" in _text("page-en.qmd.tmpl")
    assert "fica abaixo de acelerar todo dia" in _text("page-pt.qmd.tmpl")
    assert nums["policy_ha"] < nums["const_push_ha"] < nums["oracle_ha"]
