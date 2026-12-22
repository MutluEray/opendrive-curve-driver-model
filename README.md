# Curves you can test

**OpenDRIVE road geometry, a two-point steering driver model, and real drivers' speeds on curves.**

Parametric clothoid–arc–clothoid roads are generated in ASAM OpenDRIVE, driven by simulated drivers
(two-point visual steering + curve-speed choice from a lateral-acceleration limit), replayed in the
open-source OpenSCENARIO player [esmini](https://github.com/esmini/esmini), and the speed model is
calibrated on 108 real Dutch freeway curves and tested once on 45 held-out curves.

This is a methods and skills project (scenario building in ASAM standards, a classic driver model,
calibration with honest held-out testing). It does not claim a new scientific result.

## Result

On the 45 held-out curves the calibrated driver speed model predicts V85 (85th-percentile speed where
braking ends) with **RMSE 8.1 km/h**, against **8.2 km/h** for a log-radius regression refitted on the same
training curves. Its slope of V85 on ln(radius) is 26.6 km/h, inside the data's 95 % bootstrap interval
(23.2–30.8). The pre-registered pass rule (RMSE ≤ regression + 2 km/h and slope inside the interval)
was met. **The model matches the regression; it does not beat it.** Most error is curve-to-curve scatter
(about ±15 km/h at the same radius) shared by every model, and all models under-predict curves of
100–200 m by 7–10 km/h.

![V85 vs radius](results/fig_step4_v85_radius.png)

## What is in the model

| Part | Choice |
|---|---|
| Road | straight 300 m – clothoid – 45° arc – clothoid – straight 300 m, one lane each way, OpenDRIVE via `scenariogeneration` (`create_road`) |
| Vehicle | kinematic bicycle (wheelbase 2.8 m), steering-angle and steering-rate limits |
| Steering | two-point law (form of Salvucci & Gray 2004): steering rate from the rates of the near-point and far-point angles plus the near angle; near point 6.2 m ahead; far point = tangent point of the inner lane edge, else the lane centre 2 s ahead |
| Steering noise | Ornstein–Uhlenbeck noise on steering rate, set so straight-road SDLP = 0.15 / 0.20 / 0.25 m |
| Speed | curve speed where a_lim(v) + g·superelevation = v²/R, with a_lim = a0 − b·v² (M3, chosen by cross-validation over M1–M3); a0 lognormal across drivers; braking ahead of the curve |

Steering gains were chosen on synthetic tuning roads only (never on real data). The two parameters
k_f and k_I ended on the lowest value of the tuning grid; this is stated, not hidden.

## Data

Vos, J., Farah, H. & Hagenzieker, M. *Data underlying the publication: Speed behaviour upon approaching
freeway curves.* 4TU.ResearchData, doi:[10.4121/e298fc48-daa8-436f-a5f7-a12030f6ebed](https://doi.org/10.4121/e298fc48-daa8-436f-a5f7-a12030f6ebed), CC BY 4.0.
153 curves, radius 60–801 m, 1,481,905 floating-car profiles. The raw file is downloaded by the scripts
and not stored in this repository. `results/curves.csv` (per-curve geometry and the train/test split) is
derived from it under CC BY 4.0. The CSV has no curve or section id: curves were identified from their
geometry and split by curve, so neighbouring curves of one freeway section can fall on both sides of the
split (test error may be slightly optimistic).

Argoverse 2 was checked as a second source and failed the pre-set coverage gate (10 usable curves of 20
needed), so it is not used.

## Limitations

- Lateral behaviour is model behaviour: it is not validated against real lane positions, and the classic
  two-point model is known to fit individual curve steering poorly.
- The model does not adapt to lane width; lane width only changes the margins.
- Time to line crossing and steering rate are proxies, not workload measures.
- Speeds were calibrated on navigation-app users, who drive faster than average (per the data authors).
- No grade or sight-distance effects; the desired-speed cap is not identified by the data (it never binds below R 800 m).

## Development notes

Two steering bugs were found when the simulation video showed a car leaving the lane, and were fixed
before the final runs: (1) the tangent point was selected with the wrong sign and was never used;
(2) a nearest-sample road lookup caused speed-dependent aliasing (lane departures at about 54, 90 and
130 km/h). The held-out speed test does not use the steering model and was not affected.

## Run it

Apple Silicon Mac, Python 3.11, no GPU. `pip install -r requirements.txt`, then:

```
curl -L -o esmini-bin_macOS.zip https://github.com/esmini/esmini/releases/latest/download/esmini-bin_macOS.zip
unzip -q esmini-bin_macOS.zip
python3 dr2_step0_tools.py --esmini esmini     # OpenDRIVE geometry vs esmini RoadManager
python3 dr2_step0_vos_4tu.py                    # licence + variables of the curve data
python3 dr2_step0b_vos_extract.py               # download, per-curve table, fixed split, delete raw
python3 dr2_step3_tune.py                       # steering gains + noise (synthetic roads only)
python3 dr2_step4_calibrate.py                  # speed models, one-shot held-out test
python3 dr2_step3_grid.py --calibrated          # 126-road behaviour grid
python3 dr2_step5_build_demo.py                 # browser demo -> curve_demo.html
python3 dr2_step5_video.py                      # simulation video -> dr2_curves_video.mp4
./esmini/bin/esmini --window 60 60 1200 600 --osc scenarios/R100_A35_w325_L_playback.xosc
```

## Files

| File | Role |
|---|---|
| `dr2_geometry.py` | OpenDRIVE road builder, geometry sampler, OpenSCENARIO playback writer |
| `dr2_driver.py` | driver–vehicle model (vectorised over drivers) and metrics |
| `dr2_step0_*.py`, `dr2_step0b_vos_extract.py` | tool and data gates |
| `dr2_step3_tune.py`, `dr2_step3_grid.py` | gain/noise tuning, geometry grid |
| `dr2_step4_calibrate.py` | speed-model calibration and the held-out test |
| `dr2_step5_build_demo.py`, `curve_demo_template.html` | browser demo |
| `dr2_step5_video.py` | simulation video |
| `results/` | parameters, test results, grid table, figures |
| `scenarios/` | example OpenDRIVE roads and esmini playback files |

## Credits

Eray Mutlu. Curve data: Vos, Farah & Hagenzieker (4TU.ResearchData, CC BY 4.0). Tools: esmini,
scenariogeneration (both open source).
