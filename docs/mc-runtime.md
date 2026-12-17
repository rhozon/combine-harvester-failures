# Monte Carlo runtime

Measured on 17 Dec 2026 on a 12-core laptop (31 GB), while the truth run used six other cores:

```
python -m scripts.mc --scenario a --reps 5 --heavy-reps 2 --machines 40 --jobs 2
```

| Piece, per replication at 40 machines (350 thousand windows) | Seconds |
|---|---|
| Simulate the fleet and build the panel | about 200 |
| C1, C2, C3, C4, C8, C9 together | 12 |
| C5 g-formula, 20 cluster bootstrap draws | 125 |
| C6 double ML | 299 |
| C7 causal forest | 118 |

The whole quick run took 18 minutes on two jobs. Simulation and the three heavy methods grow about linearly
with the number of machines.

## Projection

| Fleet per replication | Fast reps | Heavy reps | Jobs | Hours |
|---|---|---|---|---|
| 400 machines (as planned) | 100 | 30 | 6 | more than 100 |
| 400 machines | 100 | 20 | 6 | more than 90 |
| 100 machines (f keeps 40) | 50 | 20 | 6 | 12 to 16 |
| 40 machines in every scenario | 100 | 30 | 6 | 8 to 10 |

Hours are for the seven scenarios (a to f and fire) once the truth run has finished.

## Failures seen in the quick run

- C9: in 2 of 5 replications the instrument had no usable variation in a 40-machine fleet ("instruments do
  not have full column rank"). These replications count as failures, not as estimates.
- C4: in 1 of 5 replications the weighted fit did not converge ("SVD did not converge") after the cumulative
  weights collapsed.
