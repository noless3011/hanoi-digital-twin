# Neural behaviour experiment: results

**0 of 5 hidden behaviours discovered** (network effect at least 40% of the ground truth's, in both the probe and the closed-loop run).

| Hidden behaviour | Probe | Closed loop | Share of the effect reproduced in closed loop |
| --- | --- | --- | --- |
| Buses leaving by the east road stop 6 s at the bus stop | no | no | -19% |
| Vehicles keep a 3 s gap behind buses | no | no | 1% |
| Motorcycles start when green is 2 s away | no | yes | 192% |
| Cars and motorcycles turning right ignore red | no | - | - |
| Motorcycles move right when a faster vehicle is close behind | no | no | 9% |

## Probes

Same situation with and without the trigger. Acceleration in m/s² (lateral speed in m/s for tailgating, positive = to the right). The rules answer instantly; the network predicts the average over the next 0.5 s.

| Hidden behaviour | Situation | Rules, hidden on | Rules, hidden off | Network |
| --- | --- | --- | --- | --- |
| bus_stop | bus 5 m into the east exit at 6 m/s | -1.44 | +0.68 | +0.09 |
| bus_stop | same bus on the west exit | +0.68 | +0.68 | +0.07 |
| bus_shy | car 12 m behind a bus, both 7 m/s | -6.88 | -0.15 | +0.00 |
| bus_shy | car 12 m behind a car | -0.15 | -0.15 | -0.13 |
| light_jump | motorcycle stopped at red, green in 1.5 s | +2.20 | -0.00 | +0.15 |
| light_jump | same, green in 8 s | -0.00 | -0.00 | +0.10 |
| right_on_red | car stopped at red, turning right | +1.60 | -0.00 | -0.14 |
| right_on_red | same car going straight | -0.00 | -0.00 | +0.04 |
| tailgate_yield | motorcycle at 6 m/s, car 1.5 m behind at 8 m/s | +1.00 | +0.00 | +0.02 |
| tailgate_yield | same motorcycle, nobody behind | +0.00 | +0.00 | +0.02 |

## Closed loop (2 min, traffic seed the network never saw)

| Statistic | Rules, hidden on | Rules, hidden off | Network |
| --- | --- | --- | --- |
| bus_stop: east exit buses stopping | 0.67 | 0.00 | 0.00 |
| bus_stop: other exit buses stopping | 0.00 | 0.00 | 0.12 |
| bus_shy: median time gap behind bus s | 4.74 | 1.72 | 2.18 |
| bus_shy: median time gap behind others s | 1.93 | 1.90 | 2.31 |
| light_jump: motorcycle crossed before green | 0.31 | 0.00 | 0.60 |
| light_jump: car crossed before green | 0.00 | 0.00 | 0.00 |
| light_jump: median motorcycle crossing s before green | -4.35 | -5.50 | 1.70 |
| right_on_red: cars right crossing on red | 0.00 | 0.00 | 0.33 |
| right_on_red: cars straight crossing on red | 0.00 | 0.00 | 0.46 |
| tailgate_yield: mean rightward speed tailgated | 0.35 | -0.02 | 0.01 |
| tailgate_yield: mean rightward speed otherwise | -0.00 | 0.01 | 0.01 |
| general: median speed motorcycle | 0.01 | 1.35 | 0.05 |
| general: median speed car | 0.01 | 0.66 | 0.01 |
| general: median speed bus | 0.02 | 0.85 | 0.10 |
| general: stopped share | 0.66 | 0.42 | 0.61 |
| general: vehicles per minute | 103.50 | 115.00 | 104.50 |
| general: overlaps per frame | 0.07 | 0.33 | 19.00 |

Safety interventions on the network (braking for a vehicle under 0.5 m ahead, or blocking a sideways move into a neighbour): 5945.5 per minute.

## Training

Validation RMSE: acceleration 0.701 m/s² (predicting the average: 0.918), lateral speed 0.388 m/s (average: 0.401).
