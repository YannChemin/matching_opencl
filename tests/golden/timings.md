# P0 timing baseline

The addon `i.coregistration.opencl` (installed binary of
2026-12-02, addon commit 3832275) on the P0.1 pairs, one row per
golden run: `device_s`/`match_s` the module's own stage timings,
`tiles` the tile count, `wall_s` the whole module run, points and
inliers from the points table, and whether the mains supply was
online in the logged `upower` state (benchmarks on mains only,
TODO Section 4). Library runs must not be slower on the same
device and power state (TODO Section 6).

## Pair runs (run_all.sh)

| pair | matcher | device_s | match_s | tiles | wall_s | points | inliers | AC |
|---|---|---|---|---|---|---|---|---|
| expeSiteAlpha_lidar | disk | 13.0 | 1.0 | 4 | 15.49 | 1160 | 16 | yes |
| expeSiteAlpha_lidar | eloftr | 23.3 | 0.0 | 4 | 25.02 | 142 | 12 | yes |
| expeSiteAlpha_lidar | matchanything | 23.1 | 0.0 | 4 | 25.8 | 12 | 0 | yes |
| expeSiteAlpha_lidar | roma | 94.9 | 0.1 | 4 | 99.8 | 1 | 0 | yes |
| expeSiteAlpha_lidar | roma_v2ref | 59.4 | 0.1 | 4 | 62.89 | 0 | 0 | yes |
| s2_ream | disk | 0.3 | 0.7 | 1 | 1.36 | 362 | 240 | yes |
| s2_ream | eloftr | 0.6 | 0.0 | 1 | 1.19 | 882 | 744 | yes |
| s2_ream | matchanything | 0.6 | 0.0 | 1 | 1.32 | 1052 | 767 | yes |
| s2_ream | roma | 16.6 | 0.0 | 1 | 19.36 | 725 | 725 | yes |
| s2_ream | roma_v2ref | 13.7 | 0.0 | 1 | 15.84 | 608 | 608 | yes |

## Synthetic scenarios (run_synthetic_all.sh, eval_synthetic.py)

The synthetic runs do not log `upower` per run; the driver logged
the mains state once at campaign start (`tests/golden/run_log.txt`,
AC online).

| scenario | matcher | device_s | match_s | tiles | wall_s | points | median_err (cells) | AC |
|---|---|---|---|---|---|---|---|---|
| translation | disk | 118.9 | 0.5 | 9 | 122.92 | 22047 | 0.298 | ? |
| affine | disk | 119.1 | 0.5 | 9 | 123.23 | 25037 | 0.25 | ? |
| smooth | disk | 114.2 | 0.6 | 9 | 118.33 | 24943 | 0.267 | ? |
| objects | disk | 109.6 | 0.5 | 9 | 113.35 | 23387 | 0.294 | ? |
| radiometric | disk | 109.4 | 0.4 | 9 | 112.96 | 19027 | 0.376 | ? |
| translation | eloftr | 110.0 | 0.5 | 9 | 113.68 | 22047 | 0.298 | ? |
| affine | eloftr | 109.5 | 0.5 | 9 | 113.3 | 25037 | 0.25 | ? |
| smooth | eloftr | 109.5 | 0.6 | 9 | 113.45 | 24943 | 0.267 | ? |
| objects | eloftr | 109.6 | 0.5 | 9 | 113.38 | 23387 | 0.294 | ? |
| radiometric | eloftr | 109.3 | 0.4 | 9 | 112.87 | 19027 | 0.376 | ? |
| translation | matchanything | 110.2 | 0.5 | 9 | 113.93 | 22047 | 0.298 | ? |
| affine | matchanything | 109.7 | 0.5 | 9 | 113.52 | 25037 | 0.25 | ? |
| smooth | matchanything | 114.6 | 0.6 | 9 | 118.67 | 24943 | 0.267 | ? |
| objects | matchanything | 129.4 | 0.6 | 9 | 133.82 | 23387 | 0.294 | ? |
| radiometric | matchanything | 122.5 | 0.5 | 9 | 127.16 | 19027 | 0.376 | ? |
| translation | roma | 129.9 | 0.6 | 9 | 134.17 | 22047 | 0.298 | ? |
| affine | roma | 140.9 | 0.6 | 9 | 145.53 | 25037 | 0.25 | ? |
| smooth | roma | 126.2 | 0.7 | 9 | 130.41 | 24943 | 0.267 | ? |
| objects | roma | 163.5 | 0.6 | 9 | 169.53 | 23387 | 0.294 | ? |
| radiometric | roma | 127.8 | 0.5 | 9 | 132.84 | 19027 | 0.376 | ? |
| translation | roma_v2ref | 120.7 | 0.6 | 9 | 124.62 | 22047 | 0.298 | ? |
| affine | roma_v2ref | 120.0 | 0.6 | 9 | 124.08 | 25037 | 0.25 | ? |
| smooth | roma_v2ref | 127.9 | 0.7 | 9 | 132.28 | 24943 | 0.267 | ? |
| objects | roma_v2ref | 121.0 | 0.5 | 9 | 126.51 | 23387 | 0.294 | ? |
| radiometric | roma_v2ref | 117.8 | 0.5 | 9 | 122.03 | 19027 | 0.376 | ? |
