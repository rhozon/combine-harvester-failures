# Assumptions

Every machine, operator, field and failure in this repository is synthetic. Weather (NASA POWER) and
harvest windows (CONAB) are real; see `public/SOURCES.md`. This file lists each generator parameter,
the value or range used, and what anchors it. Literature entries are in `docs/literature.md`.

Units: material other than grain (MOG) feed rate in kg/s, yield in sacks of 60 kg per hectare,
time in hours. There is no money anywhere in the model.

## Fleet

| Parameter | Value | Anchor |
|---|---|---|
| Machines | 400 (scenario f: 40) | design 3.1 |
| Groups | 5 to 60 machines per farm group | design 3.1 |
| Power classes | 4; nominal MOG capacity 8, 11, 14, 17 kg/s | high-capacity threshers keep loss under 1.5% at 12 to 14 kg/s (Pohorilyi Institute 2023) |
| Architecture | axial rotor (60%) and tangential cylinder with straw walkers (40%) | Miu and Kutzbach 2008, parts I and II |
| Header width | soy draper 7.6 to 12.2 m by class; corn head 4.5 to 7.2 m by class | typical 25 to 40 ft drapers and 10 to 16 row heads at 0.45 m |

## Crop and field

| Parameter | Value | Anchor |
|---|---|---|
| Yield | soy 55 to 70 sc/ha; corn 90 to 130 sc/ha (field draw) | Brazilian averages for the four states |
| MOG to grain ratio | soy 1.3, corn 0.6 (field noise 10%) | straw ratio up to 1.6 in Pohorilyi Institute 2023 |
| Straw moisture | equilibrium with hourly relative humidity, dew at night, drying through the morning; 12 to 15% in dry afternoons, 25 to 40% at dawn with dew | straw equilibrium near 18% at 85 to 90% RH; hourly moisture models in de Toro et al. 2021 |
| Hourly RH and temperature | daily POWER min/max and mean spread on a cosine cycle peaking at 05:00 (RH) and 15:00 (temperature) | standard diurnal shape |
| Green stem share | soy only; field-level, higher early in the window and after rain | Geiss et al. 2025 |
| Rain stop | daily rain at or above 6 mm stops harvest that day; 1 to 6 mm delays the start | de Toro et al. 2012 |

## Threshing, losses and plugging

| Parameter | Value | Anchor |
|---|---|---|
| Effective capacity | nominal x exp(-0.025 x max(straw moisture - 15, 0)) x (1 - 0.35 x green stem) | capacity and losses fall with straw moisture (Pohorilyi Institute 2023; Miu 2015) |
| Separation and shoe loss | 0.4% + 0.5% x exp(3 x (feed / effective capacity - 1)), rotor speed lowers it | exponential separation curve (Miu and Kutzbach 2008) |
| Plug downtime | 20 to 60 min; 10% of plugs also break a belt or shear bolt | design 3.2 |

## Failures

| Parameter | Value | Anchor |
|---|---|---|
| Subsystems on the page | plugging, belts, engine and cooling, knife, hydrostatic drive | design 8 |
| Other subsystems | bearings, concave; fire only in scenario `fire` | design 3.2 |
| Failure shares | header and knife, feeder and threshing carry most failures; most failures are sudden | Pomogaev 2025; Pavlyuk et al. 2022; Yang et al. 2022 |
| Fire origins | engine zone, cutting bar, bearings and belts; risk grows with accumulated hectares | Val-Aguasca et al. 2019 |

Values filled in by the full world (wear rates, hazards, downtimes, operator rules) are added in
the sections below as the generator is built.
