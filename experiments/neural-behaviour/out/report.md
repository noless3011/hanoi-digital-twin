# Neural behaviour experiment: results

**2 of 5 hidden behaviours discovered** in closed loop (the network reproduces at least 40% of the effect while driving).

Share of each behaviour's effect the network reproduces (100% = as strong as the true rule, 0% = absent):

| Hidden behaviour | Closed loop (main test) | On training data | Probe |
| --- | --- | --- | --- |
| Buses leaving by the east road stop 6 s at the bus stop | 0% | -73% | 46% |
| Vehicles keep a 3 s gap behind buses | 49% (discovered) | 120% | 6% |
| Motorcycles start when green is 2 s away | 2% | 50% | 2% |
| Cars and motorcycles turning right ignore red | 59% (discovered) | 76% | 57% |
| Motorcycles move right when a faster vehicle is close behind | 3% | 64% | 7% |

## Closed loop (10 min, traffic seed the network never saw)

The network drives inside the camera view; outside it, the base rules drive. Statistics inside the view.

| Statistic | Rules, hidden on | Rules, hidden off | Network |
| --- | --- | --- | --- |
| bus_stop: east exit buses stopping | 1.00 | 0.00 | 0.00 |
| bus_stop: other exit buses stopping | 0.00 | 0.00 | 0.00 |
| bus_shy: median time gap behind bus s | 4.70 | 1.82 | 3.19 |
| bus_shy: median time gap behind others s | 1.97 | 1.89 | 1.90 |
| light_jump: motorcycle crossed before green | 0.32 | 0.00 | 0.44 |
| light_jump: car crossed before green | 0.00 | 0.00 | 0.44 |
| light_jump: median motorcycle crossing s before green | -1.60 | -3.25 | -0.50 |
| right_on_red: cars right crossing on red | 0.22 | 0.00 | 0.33 |
| right_on_red: cars straight crossing on red | 0.00 | 0.00 | 0.21 |
| tailgate_yield: mean rightward speed tailgated | 0.39 | -0.00 | 0.00 |
| tailgate_yield: mean rightward speed otherwise | -0.01 | 0.00 | -0.01 |
| general: median speed motorcycle in view | 1.24 | 1.83 | 0.00 |
| general: median speed car in view | 0.90 | 1.27 | 0.00 |
| general: median speed bus in view | 1.01 | 1.47 | 0.08 |
| general: stopped share in view | 0.43 | 0.39 | 0.82 |
| general: vehicles per minute | 90.10 | 96.90 | 61.20 |
| general: overlaps per frame | 1.20 | 0.08 | 43.74 |
| general: vehicle minutes | 773.68 | 722.92 | 1100.07 |

Safety interventions on network-driven vehicles (emergency braking when more than 4 m/s² would be needed, or blocking a sideways move into a neighbour): 5451 per minute (49.55 per vehicle-minute on the road).

## On the training data

Camera-derived samples with and without the trigger: mean target (what vehicles did) and mean prediction.

| Hidden behaviour | Samples with / without | Data with | Data without | Network with | Network without |
| --- | --- | --- | --- | --- | --- |
| bus_stop | 754 / 681 | -0.37 | -0.03 | +0.09 | -0.16 |
| bus_shy | 11232 / 110426 | -0.00 | +0.05 | -0.03 | +0.02 |
| light_jump | 1579 / 40976 | +1.22 | +0.00 | +0.60 | -0.01 |
| right_on_red | 849 / 1245 | -0.64 | -1.28 | -0.75 | -1.24 |
| tailgate_yield | 26420 / 260668 | +0.16 | -0.01 | +0.08 | -0.03 |

## Probes

Hand-built situations, with and without the trigger. Average acceleration over the next 0.5 s in m/s² (lateral speed in m/s for tailgating, positive = to the right).

| Hidden behaviour | Situation | Rules, hidden on | Rules, hidden off | Network |
| --- | --- | --- | --- | --- |
| bus_stop | bus 5 m into the east exit at 6 m/s | -1.44 | +0.65 | -0.48 |
| bus_stop | same bus on the west exit | +0.65 | +0.65 | +0.49 |
| bus_shy | car 15 m behind a bus, both 4 m/s | -0.55 | +1.14 | +0.28 |
| bus_shy | car 15 m behind a car, both 4 m/s | +1.16 | +1.16 | +0.41 |
| light_jump | motorcycle first at a red line, queue behind, green in 1.5 s | +2.20 | +0.00 | +0.02 |
| light_jump | same, green in 8 s | +0.00 | +0.00 | -0.04 |
| right_on_red | car at 5 m/s, 12 m before a red line, turning right | +1.25 | -0.39 | -0.70 |
| right_on_red | same car going straight | -0.25 | -0.25 | -1.50 |
| tailgate_yield | motorcycle at 5 m/s, car 1.5 m behind at 5.5 m/s | +0.97 | +0.00 | +0.00 |
| tailgate_yield | same motorcycle, nobody behind | +0.00 | +0.00 | -0.07 |

## Training

Validation RMSE: acceleration 1.149 m/s² (predicting the average: 1.325), lateral speed 0.389 m/s (average: 0.424).
