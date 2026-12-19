# Results

## Open-loop forecast (IoU)

| predictor         |   0.4 |   1.0 |   2.0 |   mean_iou |   mean_soft_iou |
|:------------------|------:|------:|------:|-----------:|----------------:|
| constant_velocity | 0.956 | 0.859 | 0.757 |      0.858 |           0.858 |
| no_prediction     | 0     | 0     | 0.002 |      0.011 |           0.011 |
| world_model       | 0.814 | 0.692 | 0.533 |      0.683 |           0.566 |


## Closed loop

|                                 |   episodes |   success |   crash_rate |   mean_speed |   jerk_rms |   lane_changes |   predict_ms |
|:--------------------------------|-----------:|----------:|-------------:|-------------:|-----------:|---------------:|-------------:|
| ('dense', 'constant_velocity')  |         50 |      0.84 |         0.16 |       26.068 |     14.282 |           6.26 |        1.764 |
| ('dense', 'no_prediction')      |         50 |      0.62 |         0.38 |       21.614 |     29.296 |           1.4  |        1.688 |
| ('dense', 'oracle')             |         50 |      0.78 |         0.22 |       26.372 |     14.543 |           6    |      166.805 |
| ('dense', 'world_model')        |         50 |      1    |         0    |       24.408 |     20.752 |           7.82 |       10.746 |
| ('normal', 'constant_velocity') |         50 |      0.96 |         0.04 |       28.907 |      8.812 |           4.66 |        1.46  |
| ('normal', 'no_prediction')     |         50 |      0.38 |         0.62 |       25.019 |     26.155 |           1.18 |        1.413 |
| ('normal', 'oracle')            |         50 |      0.92 |         0.08 |       28.848 |      9     |           4.44 |      186.128 |
| ('normal', 'world_model')       |         50 |      1    |         0    |       28.169 |     13.943 |           8.18 |        9.355 |


## Paired bootstrap vs constant velocity (95% CI)

| density   | predictor     | vs                | metric       |   n |   diff |   ci_low |   ci_high | significant   |
|:----------|:--------------|:------------------|:-------------|----:|-------:|---------:|----------:|:--------------|
| dense     | no_prediction | constant_velocity | success      |  50 | -0.22  |   -0.38  |    -0.06  | True          |
| dense     | no_prediction | constant_velocity | crashed      |  50 |  0.22  |    0.06  |     0.38  | True          |
| dense     | no_prediction | constant_velocity | mean_speed   |  50 | -4.454 |   -5.306 |    -3.576 | True          |
| dense     | no_prediction | constant_velocity | jerk_rms     |  50 | 15.013 |    9.74  |    20.147 | True          |
| dense     | no_prediction | constant_velocity | lane_changes |  50 | -4.86  |   -5.76  |    -3.94  | True          |
| dense     | world_model   | constant_velocity | success      |  50 |  0.16  |    0.06  |     0.26  | True          |
| dense     | world_model   | constant_velocity | crashed      |  50 | -0.16  |   -0.26  |    -0.06  | True          |
| dense     | world_model   | constant_velocity | mean_speed   |  50 | -1.66  |   -2.29  |    -1.041 | True          |
| dense     | world_model   | constant_velocity | jerk_rms     |  50 |  6.47  |    2.928 |     9.701 | True          |
| dense     | world_model   | constant_velocity | lane_changes |  50 |  1.56  |    0.5   |     2.66  | True          |
| dense     | oracle        | constant_velocity | success      |  50 | -0.06  |   -0.2   |     0.08  | False         |
| dense     | oracle        | constant_velocity | crashed      |  50 |  0.06  |   -0.08  |     0.2   | False         |
| dense     | oracle        | constant_velocity | mean_speed   |  50 |  0.304 |   -0.135 |     0.761 | False         |
| dense     | oracle        | constant_velocity | jerk_rms     |  50 |  0.26  |   -2.047 |     2.244 | False         |
| dense     | oracle        | constant_velocity | lane_changes |  50 | -0.26  |   -1.12  |     0.54  | False         |
| normal    | no_prediction | constant_velocity | success      |  50 | -0.58  |   -0.72  |    -0.44  | True          |
| normal    | no_prediction | constant_velocity | crashed      |  50 |  0.58  |    0.44  |     0.72  | True          |
| normal    | no_prediction | constant_velocity | mean_speed   |  50 | -3.888 |   -4.674 |    -3.067 | True          |
| normal    | no_prediction | constant_velocity | jerk_rms     |  50 | 17.343 |   11.687 |    23.02  | True          |
| normal    | no_prediction | constant_velocity | lane_changes |  50 | -3.48  |   -3.98  |    -2.98  | True          |
| normal    | world_model   | constant_velocity | success      |  50 |  0.04  |    0     |     0.1   | False         |
| normal    | world_model   | constant_velocity | crashed      |  50 | -0.04  |   -0.1   |     0     | False         |
| normal    | world_model   | constant_velocity | mean_speed   |  50 | -0.737 |   -1.14  |    -0.351 | True          |
| normal    | world_model   | constant_velocity | jerk_rms     |  50 |  5.131 |    2.508 |     7.514 | True          |
| normal    | world_model   | constant_velocity | lane_changes |  50 |  3.52  |    2.8   |     4.22  | True          |
| normal    | oracle        | constant_velocity | success      |  50 | -0.04  |   -0.1   |     0     | False         |
| normal    | oracle        | constant_velocity | crashed      |  50 |  0.04  |    0     |     0.1   | False         |
| normal    | oracle        | constant_velocity | mean_speed   |  50 | -0.058 |   -0.108 |    -0.017 | True          |
| normal    | oracle        | constant_velocity | jerk_rms     |  50 |  0.188 |   -0.917 |     1.356 | False         |
| normal    | oracle        | constant_velocity | lane_changes |  50 | -0.22  |   -0.52  |     0.04  | False         |

