# Literature and gap check

Searches run on 2026-12-16 (Consensus semantic search, Crossref bibliographic query, web search).
Every DOI below resolved on Crossref on that date.

## Queries

1. "combine harvester threshing separation loss as a function of MOG feed rate and straw moisture"
2. "combine harvester breakdown frequency by subsystem reliability field failure data"
3. "combine harvester fires causes crop residue accumulation hot engine surfaces"
4. "green stem syndrome soybean harvest difficulty combine"
5. "diurnal variation of straw and grain moisture during harvest day dew"
6. "causal inference predictive maintenance agricultural machinery interaction of sensor signals"

## What each source anchors

| Source | Used for |
|---|---|
| Miu (2015), *Combine Harvesters: Theory, Modeling, and Design*, CRC Press. doi:10.1201/b18852 | Threshing and separation as functions of MOG feed rate; separation loss rising steeply past capacity |
| Miu and Kutzbach (2008), Modeling and simulation of grain threshing and separation in threshing units, Part I. *Computers and Electronics in Agriculture* 60(1). doi:10.1016/j.compag.2007.07.003 | Exponential separation curve used for the loss model |
| Miu and Kutzbach (2008), ... in axial threshing units, Part II. *Computers and Electronics in Agriculture* 60(1). doi:10.1016/j.compag.2007.07.004 | Axial versus tangential units differ in separation length |
| Ukrainian Pohorilyi Institute (2023), Construction of a mathematical model of the indicator of grain loss after the thresher of a grain harvester. doi:10.31473/2305-5987-2023-2-33(47)-3 | Losses rise with straw moisture (up to 30%) and straw ratio (up to 1.6); high-capacity threshers hold under 1.5% loss at 12 to 14 kg/s |
| Mirzazadeh et al. (2022), Optimized mathematical model of a grain cleaning system, *Acta Technologica Agriculturae*. doi:10.2478/ata-2022-0004 | Feed rate, fan speed and sieve opening all move cleaning losses |
| Pomogaev (2025), Selection of objects for monitoring technical condition of self-propelled agricultural machinery, *Vestnik of Kazan State Agrarian University*. doi:10.12737/2073-0462-2025-20-3-78-84 | Failure shares on 31 combines: header 15.1%, feeder 13.4%, threshing 11.6%; 76% sudden |
| Pavlyuk et al. (2022), Researching operational reliability of key combine systems in Stavropol Territory. *IOP Conf. Ser.: Earth Environ. Sci.* 996. doi:10.1088/1755-1315/996/1/012011 | 86 combines over 2015 to 2019: header, transmissions, hydraulics and threshing carry most failures; long recovery times |
| Yang et al. (2022), Reliability analysis of grain combine harvesters based on data mining technology. *INMATEH* 67. doi:10.35633/inmateh-67-21 | Cutter (knife) has the highest fault rate in the header |
| Val-Aguasca et al. (2019), Fire risks associated with combine harvesters. *Agronomy* 9(12) 877. doi:10.3390/agronomy9120877 | Fire origins: engine zone 32%, cutting bar 31%, bearings and belts 18%; risk grows with accumulated hectares; exhaust above 250 C |
| Geiss et al. (2025), Understanding green stem in soybeans. *Crop, Forage and Turfgrass Management*. doi:10.1002/cft2.70065 | Green stems stay tough after pods mature; harvest gets harder |
| de Toro et al. (2021), Effects of variable weather conditions on baled proportion of harvestable cereal straw. *Sustainability* 13(16) 9449. doi:10.3390/su13169449 | Hourly straw and grain moisture driven by weather; wet hours lost to harvest |
| de Toro, Gunnarsson, Lundin, Jonsson (2012), Cereal harvesting: strategies and costs under variable weather conditions. *Biosystems Engineering* 111(4). doi:10.1016/j.biosystemseng.2012.01.010 | Timeliness: harvest hours are lost to dew and rain; the window drives work rate choices |

## Gap check (design section 2)

- Shao et al. (2026), A causal knowledge discovery framework as an enabler for equipment prescriptive
  maintenance, *Proc. IMechE Part O*. doi:10.1177/1748006x251406362. Causal discovery (transfer entropy,
  clustering) on truck sensors. No known truth, no decision effects, no combines.
- Tang et al. (2026), Artificial intelligence powered end-to-end agricultural machinery, *Sensors* 26(19)
  6029. doi:10.3390/s26196029. Scoping review of 147 sources on sensing and fusion in farm machinery,
  blockage detection included. It states that better perception does not by itself establish better
  diagnosis and asks for links to false alarms, warning lead time and maintenance decisions.
- No source found that scores prediction and causal methods for combine stoppages against a known truth,
  or that estimates the effect of operating and maintenance decisions on combine failures. The design's
  gap sentence stands; the two 2026 works above are added to the gap table.
