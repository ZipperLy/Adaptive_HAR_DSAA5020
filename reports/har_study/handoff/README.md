# AdaptiveHAR development features and continuous sensor scenarios

This local exchange package accompanies the AdaptiveHAR data study. It covers six training participants and validation subject 101. Keep the locked test set separate. The exchange is an add-on to v1, with a different file schema. No test evaluation or external distribution is included. Credit the [PAMAP2 dataset](https://doi.org/10.24432/C5NW2H) and [Reiss and Stricker (2012)](https://doi.org/10.1109/ISWC.2012.13). The source data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include filtering, windowing, standardization, imputation, augmentation, artificial degradation and feature extraction.

## Quick start

Run `python -B load_features.py` after extracting to verify hashes and arrays. Only NumPy is required. From the extracted folder use

```python
from load_features import load, SCHEMA
X, y, ids = load("train_clean", "axis_hybrid129")
V, vy, vi = load("stream_replay", "axis_hybrid129")
Q, _, _ = load("stream_replay", "quality")
signals, _, _ = load("val_clean", "X")
print(X.shape, V.shape, SCHEMA["quality_order"])
```

## Arrays and alignment

- `inputs/train_clean.npz` contains 9,027 real windows. `val_clean` and every v1/stream condition have identical S101 order and labels, 1,932 windows each. Index files give subject, segment ID within that subject and offset in samples at 50 Hz. Each window spans 128 samples with a 64-sample stride.
- Signals `X` are float32 in NCT order. `missing_mask` is Boolean in the same order. Multiply by the channel standard deviations and add means in schema.json for approximate physical units. `y` is 0-based and `subject_id` identifies the participant. Recorded gaps were interpolated before the clean baseline was stored.
- `extra_physics` and `extra_diffusion` contain features and identifiers only for the 35,739 and 36,108 non-real rows. Concatenate each selected set with the real rows once. These rows are derived from the entire training split. Never use them directly for internal held-person folds. Synthetic IDs are bookkeeping labels.
- `v1_*` holds the nine official window-level development corruptions from v1. `stream_*` has continuous corruption before windowing at seed 42. Windows from one series share their overlapping samples. `evaluation_only` contains per-IMU injection truth [N,3,128]. Keep these Boolean arrays, true activity labels, filenames, source and subject identifiers out of the controller and feature inputs.
- For `iid`, `markov`, `replay`, `motion` and `burst10/35/65`, the truth marks newly hidden samples only. The input mask also includes native gaps. Reconstructions use linear interpolation within the segment, including future observations. For other scenarios the truth indicates the manipulated sites. Stuck signals have no injected missing flag. `failure` is flagged, and `mixed` flags only its failed site. For fault-detection experiments also test with injected flags withheld.
- `replay` samples synchronized masks from up to 1,024 consecutive training frames. `motion` samples 64 training blocks of the same length and selects the one with the closest RMS deviation of acceleration magnitude from 9.81 across sites and time. This offline simulator uses the target signal before artificial degradation. The two other probabilistic models sample independent time points or two-state Markov chains for each site.
- `rotate` rotates each site by 15 degrees about a random axis per segment. `impulse` injects one signed five-standard-deviation spike per 128-frame block at one site. `white` uses global Gaussian noise with SD 0.2. `local` and `colored` use local SD 0.5 with independent or AR(1) noise. `drift`, `stuck`, `failure` and `mixed` apply a ramp, frozen reading, zero in standardized space, or AR noise and failure at different sites. Local targets are redrawn every 512 frames, including a possible last partial block.

## Feature order

All features are computed before any learner-specific scaling. Fit column transforms on real training windows only. Each statistic below runs across all axes or triads before the next statistic. Triads follow wrist, chest, ankle, each with acceleration then angular velocity. Site direction columns use x, y, z in that site order.

- `axis90` uses 18 standardized axes and mean, SD, min, max and mean square.
- `mag30` uses six physical triad magnitudes and the same five summaries. `freq30` uses their peak and centroid frequencies followed by relative power below 3 Hz, 3 to below 8 Hz and 8 Hz or above. DC excluded.
- `robust30` uses the magnitude P10, median, P90, IQR and median absolute deviation. `mag39` and `hybrid39` append nine normalized acceleration median components to mag30 and robust30 respectively.
- Loader shortcuts `original150` and `axis_hybrid129` concatenate axis90 + mag30 + freq30 and axis90 + hybrid39. The 11 quality columns are named in schema.json. The Q25 scores summarize the channel-wise temporal median absolute second differences on X. The 3 site scores and their maximum can complement the global lower quartile.

Do not read the reported forest scores as CNN or true early-exit performance. Use the same rows and classifiers for paired feature comparisons. Summarize per participant before pooling. Seeds 43 and 44 can be regenerated with the accompanying research code.
