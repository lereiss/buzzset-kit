# BuzzSet benchmark (SAHI, keyframes)

Values in %, mean ± sample std over training seeds.

## test — mAP@.5

| model | n | all | bee | bumblebee | hoverfly | moth | small | medium | large |
|---|---|---|---|---|---|---|---|---|---|
| rfdetr_large | 3 | 53.5 ± 2.2 | 79.3 ± 1.2 | 40.7 ± 2.0 | 29.3 ± 3.2 | 64.6 ± 7.3 | 48.8 ± 3.3 | 42.8 ± 3.6 | 72.1 ± 3.1 |
| yolo26x | 3 | 48.1 ± 4.3 | 74.1 ± 1.7 | 54.1 ± 8.4 | 21.8 ± 1.2 | 42.2 ± 8.1 | 37.6 ± 1.8 | 41.1 ± 4.1 | 60.8 ± 4.7 |

## test — mAP@[.5:.95]

| model | n | all | bee | bumblebee | hoverfly | moth | small | medium | large |
|---|---|---|---|---|---|---|---|---|---|
| rfdetr_large | 3 | 32.0 ± 1.9 | 44.8 ± 0.4 | 24.8 ± 2.2 | 13.5 ± 1.5 | 45.1 ± 6.2 | 26.2 ± 1.2 | 23.8 ± 3.2 | 49.6 ± 3.0 |
| yolo26x | 3 | 30.5 ± 2.2 | 45.8 ± 0.9 | 34.4 ± 4.7 | 12.3 ± 0.3 | 29.3 ± 4.4 | 20.6 ± 0.6 | 24.7 ± 1.6 | 43.5 ± 2.6 |
