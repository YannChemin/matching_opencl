# Synthetic pairs (, 2048 x 2048 cells of reference.tif, flags - -o)

Errors in cells against the known field; inlier ratios and errors exclude points on moved objects.

| scenario | points | median_err | p90_err | inliers_1 | inliers_2 | coverage | object_leaks | inactive | lost_good | wall_s | device_s | match_s | tiles | sd_median | within_1sd | within_2sd | err_over_sd | spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| translation | 22047 | 0.298 | 1.283 | 0.8711 | 0.9521 | 0.5547 | 0 | 2857 | 0 | 124.62 | 120.7 | 0.6 | 9 | 0.3167 | 0.556 | 0.948 | 0.926 | 0.778 |
| affine | 25037 | 0.25 | 1.268 | 0.87 | 0.9589 | 0.6016 | 0 | 1939 | 0 | 124.08 | 120.0 | 0.6 | 9 | 0.3233 | 0.695 | 0.963 | 0.731 | 0.798 |
| smooth | 24943 | 0.267 | 1.505 | 0.8603 | 0.9285 | 0.5625 | 0 | 3979 | 1962 | 132.28 | 127.9 | 0.7 | 9 | 0.32 | 0.612 | 0.932 | 0.843 | 0.825 |
| objects | 23387 | 0.294 | 1.518 | 0.825 | 0.9475 | 0.5742 | 449 | 2302 | 0 | 126.51 | 121.0 | 0.5 | 9 | 0.4233 | 0.694 | 0.971 | 0.757 | 0.814 |
| radiometric | 19027 | 0.376 | 1.338 | 0.8499 | 0.9512 | 0.4805 | 0 | 2324 | 0 | 122.03 | 117.8 | 0.5 | 9 | 0.5733 | 0.715 | 0.96 | 0.705 | 0.761 |
