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

## Methods and platform

Every DOI below resolved on Crossref on 2026-12-16.

| Source | Used for |
|---|---|
| Ai and Norton (2003), Interaction terms in logit and probit models. *Economics Letters*. doi:10.1016/S0165-1765(03)00032-6 | Marginal interaction on lagged readings |
| Andersen and Gill (1982), Cox's regression model for counting processes: a large sample study. *The Annals of Statistics*. doi:10.1214/aos/1176345976 | P2 recurrent plugs |
| Athey and Wager (2021), Policy learning with observational data. *Econometrica*. doi:10.3982/ECTA15732 | Daily operation rule learned from doubly robust scores |
| Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*. doi:10.1111/ectj.12097 | C6 |
| Cinelli and Hazlett (2020), Making sense of sensitivity: extending omitted variable bias. *JRSS B*. doi:10.1111/rssb.12348 | Robustness value |
| Dorie et al. (2019), Automated versus do-it-yourself methods for causal inference. *Statistical Science*. doi:10.1214/18-STS667 | Scoring methods against a simulated known truth |
| Fine and Gray (1999), A proportional hazards model for the subdistribution of a competing risk. *JASA*. doi:10.1080/01621459.1999.10474144 | P2 competing failure modes |
| Hernán and Robins (2016), Using big data to emulate a target trial when a randomized trial is not available. *American Journal of Epidemiology*. doi:10.1093/aje/kwv254 | C8 |
| Hill (2011), Bayesian nonparametric modeling for causal inference. *JCGS*. doi:10.1198/jcgs.2010.08162 | Flexible outcome models against a known truth |
| Jenkins (1995), Easy estimation methods for discrete-time duration models. *Oxford Bulletin of Economics and Statistics*. doi:10.1111/j.1468-0084.1995.tb00031.x | P1 |
| Knol and VanderWeele (2012), Recommendations for presenting analyses of effect modification and interaction. *International Journal of Epidemiology*. doi:10.1093/ije/dyr218 | RERI and the two scales of E1 |
| Lundberg et al. (2020), From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*. doi:10.1038/s42256-019-0138-9 | SHAP interaction pairs of P3 |
| Morris, White and Crowther (2019), Using simulation studies to evaluate statistical methods. *Statistics in Medicine*. doi:10.1002/sim.8086 | Bias, coverage and their Monte Carlo errors |
| Murphy (2003), Optimal dynamic treatment regimes. *JRSS B*. doi:10.1111/1467-9868.00389 | Decisions that react to the cab (E4) |
| Prentice, Williams and Peterson (1981), On the regression analysis of multivariate failure time data. *Biometrika*. doi:10.1093/biomet/68.2.373 | P2 gap-time model |
| Robins, Hernán and Brumback (2000), Marginal structural models and causal inference in epidemiology. *Epidemiology*. doi:10.1097/00001648-200009000-00011 | C4 |
| Saxena et al. (2008), Damage propagation modeling for aircraft engine run-to-failure simulation. *PHM 2008*. doi:10.1109/PHM.2008.4711414 | A simulated fleet with known failure mechanics as a benchmark |
| VanderWeele and Ding (2017), Sensitivity analysis in observational research: introducing the E-value. *Annals of Internal Medicine*. doi:10.7326/M16-2607 | E-value |
| Wager and Athey (2018), Estimation and inference of heterogeneous treatment effects using random forests. *JASA*. doi:10.1080/01621459.2017.1319839 | C7 |
| Westreich and Greenland (2013), The Table 2 fallacy. *American Journal of Epidemiology*. doi:10.1093/aje/kws412 | Why C1 misleads |
| Wang, Liu, Krogmeier, Reibman and Buckmaster (2020), ISOBlue HD: an open-source platform for collecting context-rich agricultural machinery datasets. *Sensors* 20(20) 5768. doi:10.3390/s20205768 | What a real CAN log from a farm machine holds |

Standards for the raw layer: SAE J1939 (engine network) and ISO 11783 (ISOBUS).

