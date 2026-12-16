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
| Header width | soy draper 7.6 to 12.2 m by class; corn head 7.2 to 10.8 m by class | typical 25 to 40 ft drapers and 16 to 24 row heads at 0.45 m |

## Crop and field

| Parameter | Value | Anchor |
|---|---|---|
| Yield | soy 55 to 70 sc/ha; corn 90 to 130 sc/ha (field draw) | Brazilian averages for the four states |
| MOG to grain ratio | soy 1.3, corn 0.8 (field noise 10%) | straw ratio up to 1.6 in Pohorilyi Institute 2023 |
| Straw moisture | equilibrium with hourly relative humidity, dew at night, drying through the morning; 12 to 15% in dry afternoons, 25 to 40% at dawn with dew | straw equilibrium near 18% at 85 to 90% RH; hourly moisture models in de Toro et al. 2021 |
| Hourly RH and temperature | daily POWER min/max and mean spread on a cosine cycle peaking at 05:00 (RH) and 15:00 (temperature) | standard diurnal shape |
| Green stem share | soy only; field-level, higher early in the window and after rain | Geiss et al. 2025 |
| Rain stop | daily rain at or above 6 mm stops harvest that day; 1 to 6 mm delays the start | de Toro et al. 2012 |

## Threshing, losses and plugging

| Parameter | Value | Anchor |
|---|---|---|
| Effective capacity | nominal x exp(-c x max(straw moisture - 15, 0)) x (1 - 0.35 x green stem), c = 0.020 axial, 0.035 tangential | capacity and losses fall with straw moisture (Pohorilyi Institute 2023; Miu 2015) |
| Separation and shoe loss | 0.4% + 0.5% x exp(3 x (feed / effective capacity - 1)), rotor speed lowers it | exponential separation curve (Miu and Kutzbach 2008) |
| Plugging risk per 10 min (scenarios a to d) | 0.0036 x exp(4 x (feed / nominal capacity - 0.8) + w x min(max(straw moisture - 15, 0), 15) + 1.1 x green stem), w = 0.064 axial, 0.112 tangential; x 3 when feed > 90% of capacity, straw > 22% and green stem > 0.2; rotor speed above the recommended setting lowers it | log risk additive in feed and wetness, so wet straw multiplies the risk by the same factor at any feed; the tangential cylinder is more sensitive to wet straw (Miu and Kutzbach 2008) |
| Plugging risk, scenario e | steps at feed / effective capacity of 0.95 and 1.15, times 1 + 1.5 x material built up in the rotor (capped at 2.5) | the true risk outside the form of the models: thresholds and saturation (design 6) |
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
