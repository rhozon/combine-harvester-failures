# What Stops a Combine Mid-Harvest

**All machine, operator, field and failure data in this repository are synthetic.** The daily weather
(NASA POWER) and the harvest calendars (CONAB) are real. No maker publishes combine failure logs, so,
as prognostics research did with simulated engines (Saxena et al., 2008), this case builds a fleet whose every
cause is known and scores the methods against it.

## The question

A combine stops for two kinds of reasons: the rotor plugs, and a part fails (a belt, a bearing, the
engine cooling, the knife, the hydrostatic drive, the concave). The cab already sees a lot: rotor
pressure, belt slip, engine load, coolant temperature, grain moisture. Two different questions follow.

- **Signal.** Which readings, alone or together, warn that a stop is coming in the next 30 minutes?
- **Lever.** Which decisions change the risk: how hard to feed the machine, when to start in the morning,
  how often to blow the radiator screen, the rotor speed, a full pre-season review?

A good answer to the first is not an answer to the second. Belt slip warns of a plug, but it rises
because the operator is feeding too hard; telling the operator to watch the slip gauge does not tell
them how hard to feed. This repository measures both questions against the same known truth.

## The world

- 400 combines over three soybean and corn seasons in four municipalities: Sorriso (MT),
  Rio Verde (GO), Cascavel (PR) and Cruz Alta (RS), in 10-minute windows of operation.
- **Real:** daily weather at each municipal seat (NASA POWER) and the harvest windows of each crop and
  state (CONAB); see `public/SOURCES.md`.
- **Synthetic:** machines (axial and tangential rotors, four power classes), operators, farm groups,
  fields, crop state (straw moisture, green stem, yield), sensors, wear, the six failure modes and
  plugging. Every parameter and its anchor is in `ASSUMPTIONS.md`.
- **The traps** a real fleet has and a naive analysis misses: the rain forecast makes operators
  feed harder, start on wet straw and skip the screen blow; operators cut the feed when the rotor
  pressure climbs, so the decision depends on the cab's own past; rotor pressure sits between feed and
  plugging; operator skill and farm-group management stay hidden; automatic feed control sits on the
  bigger groups' machines; telemetry drops more often in fields far from town (and, in scenario d, on wet
  straw); troubled machines leave for the dealer.

## The truth, by intervention

The truth is not a coefficient picked from the generator. Each quantity comes from running the
generator twice on the same weather, crops and operators, once under each choice, and comparing.

- **E1:** the excess risk when two readings are high together, on the additive (RERI) and the
  multiplicative scale.
- **E2:** the effect of each decision on plugs per 100 hours, hours stopped, grain lost, area per hour
  and hectare-equivalents. Feeding at 90% instead of 70% of capacity adds 2.03 plugs per 100
  operating hours.
- **E3:** the same effects by crop, straw moisture, green stem and rotor.
- **E4:** the best daily operation rule of depth two, and its value against fixed actions.

The generator was revised once, after a pilot that already compared methods with an earlier truth. From then
on its code, configuration and weather were fixed by hash at the tag `world-v1`, and every file under
`results/` records the same hashes; the methods' own code was fixed after the tag, never the generator.

## Signal: what warns of a plug

Prediction methods were trained on 280 machines over two seasons and scored on
120 other machines in the last season (1,595 plugs in 330,276 windows).

| Method | AUC, plug in the next 30 minutes | Calibration slope |
|---|---|---|
| P1 discrete-time hazard with a machine frailty | 0.610 | 0.84 |
| P3 gradient boosting on the same windows | 0.606 | 0.75 |

An alarm on P1 warned of 16% of the plugs at least 10 minutes ahead, with a median lead of
50 minutes and 1.0 false alarms per machine-day.

**Which readings warn together.** Of the 45 pairs of readings, 17 combinations carry
excess risk in the truth (listed at the end).

| Method | Combinations reported | True among them |
|---|---|---|
| Additive interaction (RERI) on P1 | 9 | 9 |
| Product term of P1 | 6 | 6 |
| Ai and Norton marginal interaction, lagged readings | 0 | 0 |
| Ten strongest SHAP pairs of P3, among all its inputs | 10 | 0 |
| Ten strongest SHAP pairs of P3, among the pairs of readings only | 10 | 2 |

No lagged pair clears the Bonferroni bar on the Ai and Norton scale. The SHAP pairs over all inputs are real
predictors (feed target, rain forecast, hour, plug history) but not pairs of readings, so none can match the truth.

## Lever: what changes the risk

The question for every method: how many more plugs per 100 operating hours does feeding at 90% of capacity
cause, against 70%? Truth: 2.03.

**One fleet of 400 machines.**

| Method | Estimate | 95% interval |
|---|---|---|
| C1 regression with every reading as a control | 0.81 | 0.68 to 0.94 |
| C2 adjustment set read from the causal graph | 1.56 | 1.44 to 1.67 |
| C3 machine and operator fixed effects | 1.74 | 1.61 to 1.87 |
| C4 marginal structural model, weights cut at 1% and 99% | 1.05 | 0.46 to 1.64 |
| C5 parametric g-formula | 1.84 | 1.74 to 1.93 |
| C6 double machine learning | 1.89 | 1.78 to 2.00 |

Without the cut, C4 gives 0.12 on an effective sample of 1.0 machines and no
interval; with the cut it rests on 89 effective machines. C7 (causal forest), asked for the
effect by crop and rotor, misses it by 0.29 plugs per 100 hours (root mean square across the cells).

**50 fleets of 100 machines** (C5, C6 and C7 on 20). Bias and coverage of the
95% interval, each with its Monte Carlo standard error:

| Method | Bias | Coverage |
|---|---|---|
| C1 | -1.04 (0.03) | 0% (0%) |
| C2 | -0.28 (0.03) | 32% (7%) |
| C3 | -0.11 (0.03) | 86% (5%) |
| C4 | -0.96 (0.08) | 56% (7%) |
| C5 | -0.14 (0.04) | 70% (10%) |
| C6 | +0.03 (0.04) | 85% (8%) |
| C7 | +0.07 (0.04) | 100% (0%) |

Why C2 falls short (`results/causal/world-v1_a_c2_sets.json`, same fleet, written by `scripts/c2_sets.py`). The
set C2 uses (`rotor.causal.C2_ADJUST`) leaves out four observed variables the graph lists (automatic feed control,
distance to the dealer, the day's rain, yield); with them C2 goes from 1.56 to
1.65. Adding the hidden operator skill and farm-group management, which no real fleet can do,
moves it only to 1.67; adding the hidden crop state (straw moisture, green stem) moves it
to 1.85; with every hidden cause it is 1.87, still short of
2.03. C2 read as a risk ratio (1.50) has an E-value of 2.37 (VanderWeele and Ding,
2017) and a robustness value of 71% (Cinelli and Hazlett, 2020): a hidden cause would need a risk ratio of
that size with both the feed and the plug, or to explain that share of what is left of both, to explain the effect
away.

**Where each method breaks.** Bias, with coverage in brackets:

| Scenario | C1 | C2 | C3 | C5 | C6 |
|---|---|---|---|---|---|
| a, base | -1.04 (0%) | -0.28 (32%) | -0.11 (86%) | -0.14 (70%) | +0.03 (85%) |
| b, skill also plugs the rotor directly | -1.17 (0%) | -0.33 (30%) | -0.29 (50%) | -0.16 (60%) | -0.04 (85%) |
| c, automatic feed control on most machines | -0.52 (18%) | -0.31 (64%) | -0.21 (78%) | +0.01 (70%) | +0.36 (50%) |
| d, telemetry drops on wet ground | -1.06 (0%) | -0.28 (40%) | -0.09 (88%) | -0.20 (25%) | +0.01 (90%) |
| e, plugging by threshold, not a smooth curve | -1.51 (0%) | -0.08 (76%) | +0.58 (14%) | -0.17 (55%) | +0.69 (10%) |
| f, 40 machines | -1.07 (0%) | -0.25 (64%) | -0.07 (90%) | -0.11 (70%) | -0.04 (95%) |

One fleet against many: the single fleet's C2 has a bias of -0.47; over the 50 base-case fleets
of 100 machines its bias averages -0.28 (0.03), with a spread of
0.13 for one fleet. Scenario f (40 machines) averages -0.25, so the Monte Carlo
does not show the bias growing with the fleet; the gap is one draw or a change between 100 and
400 machines that the study did not run.

**A full pre-season review against a partial one** (truth -0.39 hours stopped per 100 hours):
the target-trial emulation C8 gives -0.62 (-0.97 to -0.26); a shortage of technicians at the
dealer as an instrument (C9) gives -0.62 (-1.36 to +0.12); the distance to the dealer,
an instrument that also lengthens every repair, gives +2.44 (-0.71 to
+5.59). Over the 50 fleets, C8 covers the truth in 92% of them.

## Decisions: area, grain and hours at once

Each decision moves three things. The truth per machine-season, scenario a:

| Decision | Plugs per 100 h | Hours stopped per 100 h | Sacks lost per ha | Hectares per hour | Hectare-equivalents |
|---|---|---|---|---|---|
| Feed at 90% instead of 70% of capacity | +2.03 | +1.82 | +0.26 | +1.59 | +680 |
| Rotor speed high instead of low | -2.51 | -1.26 | -0.23 | +0.00 | +112 |
| Wait for the dew instead of starting at 8 h | -0.06 | -0.08 | -0.01 | +0.20 | -260 |
| Blow the radiator screen every 4 h instead of 10 h | +0.01 | -0.04 | +0.01 | +0.01 | -75 |
| Cut the feed when rotor pressure climbs | -0.08 | -0.08 | -0.08 | +0.10 | +62 |
| Automatic feed control on instead of off | +0.01 | +0.01 | -0.39 | +0.46 | +254 |
| Full pre-season review instead of partial | +0.08 | -0.39 | +0.01 | +0.24 | +138 |
| Wait for dry straw, steady feed at 80% and automatic control together, against what operators do | -0.60 | -0.48 | -0.32 | -0.09 | +282 |

A hectare-equivalent is a hectare harvested, less the grain lost (in hectares of the field's yield) and less the
hours stopped (in hectares the machine would have cut). The best daily rule of depth two in the truth reaches
4,444 hectare-equivalents per machine-season; always pushing gives 4,383, always steady
3,657, always careful 3,241. The rule learned from the data (doubly robust
scores, depth two) reaches 3,891, 553 short of the best.

## Data quality

The same estimators ran on 20 machines over 15 days of raw CAN frames with
5% of each defect injected (gaps, stuck and out-of-range sensors, duplicated and
out-of-order frames, cleared fault codes, an uncalibrated mass flow, a loss-sensor gain, a drifting moisture
sensor, a swapped header), once through the careful ETL and once through a careless one.
The comparison of the careful and careless pipelines applies to corn only; soybeans were outside the cut. Change in the C2 estimate: -0.48 plugs per
100 hours (careful 0.88, standard error 0.53; careless 0.39,
standard error 0.59, so within the noise of one slice); C4: +0.01; C5: -0.31. C4 sits near zero in both runs on this slice
(+0.01 careful, +0.02 careless), so its small change says nothing.

## Limits

- The fleet is synthetic. The case measures methods against a known truth; it says nothing about the failure
  rate of any real machine.
- The truth comes from this generator. A method that wins here wins on this generator's causal structure; scenario
  e changes the shape of plugging to check how much the ranking depends on it.
- Straw moisture and green stem drive plugging and have no sensor of their own, which caps how well any method
  ranks the next 30 minutes.
- Only the feed level and the pre-season review have estimators; the other decisions come from the truth alone.
  The sensitivity analysis runs only in scenario a; C4 does not weight for machines that leave the log for repair;
  C5 compares fixed feed levels, not rules that react to the cab; the learned rule picks only the feed, not the
  start hour or the screen blow.
- C8 and C9 cluster their standard errors by machine, while the review and the instrument vary by machine and by
  dealer group; the C9 intervals are narrower than they should be.
- The data-quality slice has no recorded feed target: both pipelines rebuild it from speed, header width and
  yield.
- Three shortcuts in the generator stay; removing any changes code the hashes cover and means rerunning the truth
  and the Monte Carlo. The decision rules read the straw moisture expected at 10 h; the learned rule is trained on
  area minus hours stopped, without grain loss, which the log does not record (its value in the truth includes the
  loss). Failures inside a telemetry gap fall outside every window, so C8 and C9 do not count them.
  `World.observed()` keeps each repair's exact downtime, as a complete service record would.

## What the truth holds

Combinations of readings with excess risk of a plug in the next 30 minutes, on the additive scale:

- Belt slip and engine speed: less than additive
- Belt slip and oil pressure: more than additive
- Belt slip and feed (share of capacity): more than additive
- Coolant temperature and engine speed: less than additive
- Coolant temperature and radiator screen clogging: more than additive
- Grain moisture and coolant temperature: less than additive
- Grain moisture and oil pressure: more than additive
- Grain moisture and radiator screen clogging: less than additive
- Grain moisture and feed (share of capacity): more than additive
- Rotor pressure and belt slip: more than additive
- Rotor pressure and engine speed: less than additive
- Rotor pressure and oil pressure: more than additive
- Rotor pressure and feed (share of capacity): more than additive
- Radiator screen clogging and engine speed: less than additive
- Radiator screen clogging and oil pressure: less than additive
- Feed (share of capacity) and engine speed: less than additive
- Feed above 0.9, straw moisture above 22% and green stem above 0.2: more than additive

Hidden in the generator and never handed to any method: operator skill, farm-group management, wear of each part,
straw moisture and green stem. The frozen truth files are under `results/truth/world-v1/`.

## Reproduce

Python 3.12. Timings are from one 12-core laptop; the truth ran with 3 workers.

```bash
pip install -e ".[dev]"
python -m rotor.weather                                # NASA POWER download, a few minutes
python -m scripts.truth --world world-v1               # E1 to E4 for every scenario, about 11 hours
python -m scripts.run_prediction --world world-v1      # P1 to P4, about 10 minutes
python -m scripts.run_causal --world world-v1          # C1 to C9, sensitivity, policy, ETL, about 61 minutes
python -m scripts.mc --scenario a --reps 50 --heavy-reps 20 --machines 100   # one scenario, a few hours
python -m scripts.export_app                           # app/data.json and the CSV sample
```

`docs/mc-runtime.md` explains the Monte Carlo sizes.

## Tests

158 tests (`pytest`); the 4 slow ones run with `pytest -m slow`.

## License

MIT.
