"""The causal graph of design section 3.4, and back-door adjustment sets over its observed nodes."""
from __future__ import annotations

from dataclasses import dataclass, field

HIDDEN = {"operator_skill", "group_management", "straw_moisture", "green_stem", "wear"}

EDGES = [
    # the rain rush: the forecast moves the decisions and, through the weather, the straw
    ("rain_forecast", "throughput_target"), ("rain_forecast", "hour"), ("rain_forecast", "blow_interval"),
    ("rain_forecast", "rain_mm"), ("rain_mm", "straw_moisture"), ("rain_prev", "straw_moisture"),
    ("hour", "straw_moisture"), ("rh_day", "straw_moisture"), ("rh_day", "grain_moisture"),
    ("hour", "grain_moisture"), ("straw_moisture", "plug"), ("grain_moisture", "plug"),
    # the decision and its mediator
    ("throughput_target", "rotor_pressure"), ("throughput_target", "belt_slip"), ("throughput_target", "plug"),
    ("rotor_pressure", "plug"), ("belt_slip", "plug"), ("straw_moisture", "rotor_pressure"),
    # feedback: the readings of the last window move the next decision
    ("rotor_pressure_lag", "throughput_target"), ("belt_slip_lag", "throughput_target"),
    ("rotor_pressure_lag", "plug"), ("plug_lag", "throughput_target"), ("plug_lag", "plug"),
    # field, crop and machine
    ("crop", "throughput_target"), ("crop", "plug"), ("crop", "straw_moisture"), ("crop", "green_stem"),
    ("days_into_window", "throughput_target"), ("days_into_window", "green_stem"), ("green_stem", "plug"),
    ("muni", "rain_forecast"), ("muni", "rh_day"), ("architecture", "plug"), ("architecture", "throughput_target"),
    ("power_class", "throughput_target"), ("power_class", "rotor_pressure"), ("yield_sc_ha", "rotor_pressure"),
    ("yield_sc_ha", "throughput_target"),
    # hidden people and groups
    ("operator_skill", "throughput_target"), ("operator_skill", "plug"), ("operator_skill", "blow_interval"),
    ("group_management", "auto_feed"), ("group_management", "review_full"), ("group_management", "failure"),
    ("auto_feed", "throughput_target"), ("auto_feed", "plug"),
    # maintenance, instruments and failures
    ("review_full", "wear"), ("wear", "failure"), ("dealer_shortage", "review_full"),
    ("dealer_km", "review_full"), ("dealer_km", "group_management"), ("blow_interval", "engine_cooling"),
    ("plug", "failure"),
]


@dataclass
class DAG:
    edges: list = field(default_factory=lambda: list(EDGES))
    hidden: set = field(default_factory=lambda: set(HIDDEN))

    def parents(self, v):
        return {a for a, b in self.edges if b == v}

    def children(self, v):
        return {b for a, b in self.edges if a == v}

    def _closure(self, v, step):
        seen, todo = set(), [v]
        while todo:
            for u in step(todo.pop()):
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        return seen

    def ancestors(self, v):
        return self._closure(v, self.parents)

    def descendants(self, v):
        return self._closure(v, self.children)

    def adjustment_set(self, treatment: str, outcome: str) -> list[str]:
        """Observed pre-decision variables: ancestors of the decision or of the outcome that the decision does
        not affect. Mediators (rotor pressure, belt slip of the same window) stay out; hidden common causes
        (operator skill, group management) cannot enter, so the set is valid only if they are absent."""
        down = self.descendants(treatment)
        cand = (self.ancestors(treatment) | self.ancestors(outcome)) - down - {treatment, outcome}
        return sorted(cand - self.hidden)

    def hidden_confounders(self, treatment: str, outcome: str) -> list[str]:
        both = self.ancestors(treatment) & (self.ancestors(outcome) | {outcome})
        return sorted(both & self.hidden)
