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

## Plugging, extra terms (all scenarios)

| Parameter | Value | Anchor |
|---|---|---|
| Worn concave bars | log risk + 0.3 per unit of concave wear | design 3.2: risk depends on concave opening and bar wear |
| Concave opening | log risk + 0.03 per mm set tighter than recommended | design 3.2 |

## Wear

| Parameter | Value | Anchor |
|---|---|---|
| Components | belts, bearings, engine (cooling and lubrication), knife sections, hydrostatic drive, concave bars, DPF | design 3.2 |
| Process | gamma process per component, one step per working day; shape = hours x intensity / 0.03, jump scale 0.03, so wear only rises and does so in jumps | design 3.2 |
| Mean wear per operating hour at intensity 1 | belt 6e-4, bearing 5e-4, engine 5e-4, knife 8e-4, hydrostatic 4e-4, concave 6e-4, DPF 6e-4 (about 0.3 per season of 480 h) | scale choice: wear 1 is the end of a part's design life |
| Intensity | rotor faster than recommended wears belts (x exp(0.6 per 100 rpm)) and bearings (x exp(0.8 per 100 rpm)); feed over 90% of capacity wears belts and concave; tailings load bearings; engine load and hot air wear the engine; knife wear in soy, tripled when cutting low in stony ground; speed wears the hydrostatic drive | design 3.3, combination 2 |
| Group management (hidden) | wear rate x exp(-0.15 x management); initial wear x exp(-0.2 x management) | design 3.4 |
| Initial wear | gamma(2, 0.15) per component | machines of mixed age |
| Off-season review | full review keeps 10% to 25% of each wear level, partial keeps 50% to 70% | design 3.1 |

## Failure hazards (per operating hour)

| Kind | Base and terms | Downtime (h) |
|---|---|---|
| All | x exp(2 x wear of the component) | x (1 + 0.005 x km to the dealer) |
| Belt | 9e-5; x exp(0.5 per 100 rpm over recommended); x (1 + 1.5 x feed over effective capacity) | 2 to 8 |
| Bearing | 7.5e-5; x exp(0.7 per 100 rpm); x (1 + 0.03 per tailings point over 10%) | 4 to 24 |
| Engine and cooling | 4.5e-5; x exp(0.12 per degree over 28 C); x (1 + 0.04 x screen clog %); x (1 + 0.01 per load point over 80%) | 1 to 8 |
| Knife | 1.8e-4 on a cutterbar (corn head: x 0.02); x (1 + 0.3 for each of low cut under 8 cm, stones or terraces, speed over 8 km/h + 12 when all three meet) | 1 to 4 |
| Hydrostatic | 4.5e-5; x exp(0.05 per degree over 28 C); x (1 + 0.05 per km/h over 8) | 8 to 48 |
| Concave | 4e-5; x (1 + feed over effective capacity) | 6 to 30 |
| Fire (scenario `fire` only) | 2e-4 x (screen clog / 50)^2 x exp(0.15 per degree over 28 C) x dry air (relative humidity under 60%) | 48 to 400 |
| Competing risks | each kind draws its own time to event; the first one inside the window stops the machine | design 3.2 |
| Field repair | leaves 15% to 50% of the pre-failure wear, less in well-managed groups | imperfect repair, design 3.2 |

## Operator, automation and maintenance

| Parameter | Value | Anchor |
|---|---|---|
| Chaff blowing | every 7 operating hours (sd 1.5, 3 to 12); skilled operators and well-managed groups blow more often; rain coming doubles the interval | design 3.3 combination 3, design 3.4 rain rush |
| Rotary screen clog | grows each window with the material fed, 2.5 times faster in soy than corn and faster in dry air; blowing empties it | design 3.3 combination 3 |
| Cutterbar height | soy 10 cm (sd 2.5, lower for skilled operators); corn head 65 cm | design 3.3 combination 5 |
| Automatic feed | capable machines: logit -2.4 + 1.3 x log(group size / 10) + 0.7 if corporate; 85% of operators use it; the controller holds feed at 85% of the capacity it reads (90% with rain coming) and damps crop density swings | design 3.4 automation |
| Review choice | logit 0.9 + 0.6 x management - 1.8 x dealer short of technicians | design 3.4 instruments |
| Dealer | distance lognormal, median 35 km; 35% of dealers short of technicians in the off-season | design 3.4 |
| Group type | corporate when -0.6 + 0.8 x log(size / 10) + 1.2 x standardized log distance + noise > 0; hidden management = 0.4 x that index + noise | the distance moves the group type, so it is not a valid instrument |
| Field distance to the seat | lognormal, median 3 + 0.35 x group size km | bigger groups farm farther away |
| Stones or terraces | 20% of fields | design 3.2 |
| Telemetry gaps | per 2-hour block, 0.02 x exp(0.04 x km); scenario d adds 15% per straw point over 18% | design 3.4 connectivity |
| Sale of a machine | between seasons, logit -2.6 + 3 x (mean wear - 0.5) + 0.3 x failures that season | design 3.4 informative exit |

## Sensors

| Channel | Reading | Anchor |
|---|---|---|
| Rotor pressure | rises with feed, built-up material, wet straw and +35% per unit of concave wear | design 3.2 |
| Engine (J1939 SPN 190, 92, 110, 100, 3719, 183) | load from feed, speed and DPF soot; rpm droops over 70% load; coolant from load, air, screen clog and engine wear; oil pressure falls with engine wear and heat; soot from DPF wear; fuel from load and power class | SAE J1939 |
| Tailings and broken grain | worn concave and dry grain each add a little, together much more (+10 tailings points, +1.5 broken grain points at full wear and dry grain); faster rotor breaks more grain | design 3.3 combination 6 |
| Losses | rotor and shoe impact counts proportional to separation and shoe loss | harvest monitor |
| Active codes | coolant over 105 C, oil under 260 kPa, soot over 85%, hydrostatic charge under 1900 kPa | SAE J1939 |

## Study size

| Piece | Size | Why |
|---|---|---|
| Truth (E1 to E4) | 400 machines, 10 replications for E1, 4 for E2 and E3, 3 for E4 | design 3.5; the Monte Carlo error of each truth is in its file |
| One-fleet estimates (prediction and causal) | 400 machines | design 5 |
| Monte Carlo | 100 machines (f: 40), 50 replications, heavy methods on 20 | 400 machines would take more than 90 hours on 12 cores; see `docs/mc-runtime.md` |
| Data quality slice | 20 machines, 15 days, 5% of each defect | raw CAN frames at their own rates do not fit in memory for the whole fleet; 60 machines over 15 days (323 million frames) did not fit in 32 GB either |

