# Neural behaviour experiment: results

**3 of 5 hidden behaviours discovered** in closed loop (the network reproduces at least 40% of the effect while driving).

Share of each behaviour's effect the network reproduces (100% = as strong as the true rule, 0% = absent):

| Hidden behaviour | Closed loop (main test) | On training data | Probe |
| --- | --- | --- | --- |
| Buses leaving by the east road stop 6 s at the bus stop | 62% (discovered) | 91% | 14% |
| Vehicles keep a 3 s gap behind buses | 94% (discovered) | 101% | 55% |
| Motorcycles start when green is 2 s away | 67% (discovered) | 94% | 54% |
| Cars and motorcycles turning right ignore red | -17% | 100% | 67% |
| Motorcycles move right when a faster vehicle is close behind | 25% | 78% | 67% |

## Closed loop (10 min, traffic seed the network never saw)

The network drives inside the camera view; outside it, the base rules drive. Statistics inside the view.

| Statistic | Rules, hidden on | Rules, hidden off | Network |
| --- | --- | --- | --- |
| bus_stop: east exit buses stopping | 1.00 | 0.00 | 0.62 |
| bus_stop: other exit buses stopping | 0.00 | 0.00 | 0.00 |
| bus_shy: median time gap behind bus s | 4.70 | 1.82 | 4.54 |
| bus_shy: median time gap behind others s | 1.97 | 1.89 | 1.96 |
| light_jump: motorcycle crossed before green | 0.32 | 0.00 | 0.54 |
| light_jump: car crossed before green | 0.00 | 0.00 | 0.32 |
| light_jump: median motorcycle crossing s before green | -1.60 | -3.25 | 1.20 |
| right_on_red: cars right crossing on red | 0.22 | 0.00 | 0.10 |
| right_on_red: cars straight crossing on red | 0.00 | 0.00 | 0.14 |
| tailgate_yield: mean rightward speed tailgated | 0.39 | -0.00 | 0.10 |
| tailgate_yield: mean rightward speed otherwise | -0.01 | 0.00 | 0.00 |
| general: median speed motorcycle in view | 1.24 | 1.83 | 1.03 |
| general: median speed car in view | 0.90 | 1.27 | 0.63 |
| general: median speed bus in view | 1.01 | 1.47 | 0.17 |
| general: stopped share in view | 0.43 | 0.39 | 0.41 |
| general: vehicles per minute | 90.10 | 96.90 | 94.50 |
| general: overlaps per frame | 1.20 | 0.08 | 25.07 |
| general: vehicle minutes | 773.68 | 722.92 | 992.13 |

Safety interventions on network-driven vehicles (emergency braking when more than 4 m/s² would be needed, or blocking a sideways move into a neighbour): 66 per minute (0.67 per vehicle-minute on the road).

## On the training data

Camera-derived samples with and without the trigger: mean target (what vehicles did) and mean prediction.

| Hidden behaviour | Samples with / without | Data with | Data without | Network with | Network without |
| --- | --- | --- | --- | --- | --- |
| bus_stop | 2270 / 1155 | -0.77 | +0.54 | -0.67 | +0.52 |
| bus_shy | 14246 / 156418 | +0.03 | +0.11 | +0.06 | +0.14 |
| light_jump | 3053 / 78944 | +0.79 | -0.01 | +0.73 | -0.03 |
| right_on_red | 1839 / 5523 | -0.86 | -1.24 | -0.79 | -1.17 |
| tailgate_yield | 25739 / 350960 | +0.37 | -0.00 | +0.29 | -0.01 |

## Probes

Hand-built situations, with and without the trigger. Average acceleration over the next 0.5 s in m/s² (lateral speed in m/s for tailgating, positive = to the right).

| Hidden behaviour | Situation | Rules, hidden on | Rules, hidden off | Network |
| --- | --- | --- | --- | --- |
| bus_stop | bus 5 m into the east exit at 6 m/s | -1.44 | +0.65 | -0.22 |
| bus_stop | same bus on the west exit | +0.65 | +0.65 | +0.08 |
| bus_shy | car 15 m behind a bus, both 4 m/s | -0.55 | +1.14 | -0.13 |
| bus_shy | car 15 m behind a car, both 4 m/s | +1.16 | +1.16 | +0.80 |
| light_jump | motorcycle first at a red line, queue behind, green in 1.5 s | +2.20 | +0.00 | +1.23 |
| light_jump | same, green in 8 s | +0.00 | +0.00 | +0.03 |
| right_on_red | car at 5 m/s, 12 m before a red line, turning right | +1.25 | -0.39 | +0.57 |
| right_on_red | same car going straight | -0.25 | -0.25 | -0.39 |
| tailgate_yield | motorcycle at 5 m/s, car 1.5 m behind at 5.5 m/s | +0.97 | +0.00 | +0.66 |
| tailgate_yield | same motorcycle, nobody behind | +0.00 | +0.00 | +0.01 |

## Training

Validation RMSE: acceleration 0.508 m/s² (predicting the average: 0.932), lateral speed 0.183 m/s (average: 0.290).
