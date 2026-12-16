# Real data used

All machine, operator, field and failure data in this repository are synthetic. Two inputs are real.

## Daily weather: NASA POWER

- Source: NASA Langley Research Center, POWER Project, daily point API, community AG
  (https://power.larc.nasa.gov/). Parameters `T2M_MAX`, `T2M_MIN`, `RH2M`, `PRECTOTCORR`, `WS2M`.
- Points: the municipal seats of Sorriso (MT) -12.545/-55.711, Rio Verde (GO) -17.792/-50.919,
  Cascavel (PR) -24.956/-53.455 and Cruz Alta (RS) -28.639/-53.606. POWER resolves
  0.5 x 0.625 degrees, so the value is the grid cell that holds each seat.
- Period: 2022-07-01 to 2025-06-30 (three July-to-June years, 1,096 days per point).
- Retrieved 2026-12-16 with `python -m rotor.weather`; no missing values (flag -999) in this pull.
- File: `public/weather_daily.csv` (muni, date, tmax, tmin, rh, rain_mm, wind).
- POWER data are free to use with acknowledgement: "These data were obtained from the NASA
  Langley Research Center (LaRC) POWER Project funded through the NASA Earth Science/Applied
  Science Program."

## Harvest calendar: CONAB

- Source: Companhia Nacional de Abastecimento (CONAB), "Progresso de Safra", weekly tables
  "Plantio e Colheita" (state level), crop year 2024/25, at
  https://www.gov.br/conab/pt-br/atuacao/informacoes-agropecuarias/safras/progresso-de-safra/
- State readings used (percent of area harvested at the week end):

| State | Crop | First weeks | Last weeks |
|---|---|---|---|
| MT | soy | 19/01 1.5%, 26/01 3.6% | 20/04 99.9% |
| GO | soy | 26/01 0.3%, 09/02 10% | 20/04 100% |
| PR | soy | 19/01 2%, 26/01 10% | 20/04 99% |
| RS | soy | 02/03 2% | 20/04 63%, early May about 92% |
| MT | second-crop corn | 07/06 2.5% | 23/08 99.9% |
| GO | second-crop corn | 22/06 2% | 13/09 100% |
| PR | second-crop corn | 07/06 3% | 13/09 96% |
| RS | first-crop corn | 26/01 25% (start inferred in January) | 20/04 86% |

- Windows in `configs/calendar.yaml` run from the first week above about 1 to 3 percent to the
  week at or above about 95 percent. The same windows are applied to all three years; the
  municipality inherits its state's window. RS first-crop corn and RS soy end dates are the
  least certain (start inferred, end read from secondary reports).
