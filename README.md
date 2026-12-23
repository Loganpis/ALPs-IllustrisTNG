# Photon-to-ALP conversion in IllustrisTNG

Analysis and derived tables for 100 galaxy clusters from TNG300-1, snapshot 99, friends-of-friends groups 0 through 99. The center is the group catalog position. Each aperture has radius 200 kpc and contains 10,000 lines of sight parallel to the z axis. The reference analysis uses a 400 kpc path, both photon polarizations, the plasma phase and a radially flattened magnetic field. The electron density retains its original profile.

## Start here

Use Python 3.12. Run the following in a fresh checkout. These checks and plots require no raw TNG files or credentials.

```sh
python -m pip install -r requirements.txt
python verify_tables.py
python aggregate.py
python figures.py
python scan.py
```

[Figures](figures) include the empirical survival curves, field validation and the energy scan. [BASELINE.md](BASELINE.md) describes the baseline, propagation controls, simulation inputs and separate star formation mask. The older ALPro validation and high energy comparisons are provided as tabulated inputs to figures.py.

## Derived sightlines

Each [sightlines](sightlines) file is a compressed NumPy table. Use np.load with allow_pickle=False. Row indices are zero-based within each halo. The same row identifies the same projected position in every test. In halo_00.npz, for instance,

```python
import numpy as np
d = np.load("sightlines/halo_00.npz", allow_pickle=False)
p = d["P"][:, 5]  # 10 keV, 10^-12 eV
x = p / p.mean()
print((x > 10).sum())
```

| Column | Definition |
| --- | --- |
| u_kpc, v_kpc | Transverse offsets from GroupPos in physical kpc |
| ring, fold | Equal-area impact parameter ring 0–4 and spatial holdout fold 0–3 |
| crossings | Counts of adjacent sample pairs straddling the plasma threshold for each of the two masses |
| P | Unpolarized weak conversion probability for the 12 settings at g = 10^-14 GeV^-1 |
| settings | P column order as pairs of mass in 10^-12 eV and energy in keV |
| geometry_P | At the reference mass and 10 keV, paired flattened and original field columns, in order of increasing length 400, 600, 800 kpc |

## Reading the results

- [summary.csv](summary.csv) gives direct sightline measurements. For each cutout divide P by its own mean. The tail ratio R(t) is the equal-halo mean of measured exceedance probabilities divided by the equal-halo mean of cross-fitted five-ring Gaussian predictions.
- [calibration.csv](calibration.csv) divides R on the interpolated TNG grid by R on a control ensemble. The scale is zero for phase randomization alone, otherwise it gives the Gaussian RMS smoothing width in kpc. Use the 32-draw rows at the reference point. The four-draw scan shares the first four draws. At threshold 10 some resampled controls contain no events. Infinite upper endpoints are retained and zero_replicates counts such samples. The intervals condition on the simulated fields. The scan is much better sampled at threshold 5.
- [empirical_survival.csv](empirical_survival.csv) compares survival probabilities directly. [shells.csv](shells.csv) gives mean shell powers in G squared with frequencies in cycles per kpc. [rms_per_draw.csv](rms_per_draw.csv) reports the relative L2 distance of the smoothed RMS maps from TNG. The 3D controls keep the observed electron profiles fixed. RMS rescaling changes the spectrum.
- [lengths.csv](lengths.csv) compares direct estimates at different path lengths. [extreme_events.csv](extreme_events.csv) gives connected component labels within halos, with projected linking distances in kpc. [matched.csv](matched.csv) gives the expected crossing count from non-tail rays matched by halo and ring. Run matched.py with the raw-input caches to print paired differences.
- [spectral_rates.csv](spectral_rates.csv) compares TNG and held-out rejection percentages. The paired difference and its interval are in percentage points. [mock_spectra.csv](mock_spectra.csv) contains one row per sampled ray and coupling. The conditional one-dimensional randomization preserves each ray's magnetic auto- and cross-spectra. The noise-free test has no instrument response and does not infer a coupling limit.

## Recompute the extended tests

First follow the raw input instructions in BASELINE.md, including the phase and more runs. Work in a fresh copy. Move the supplied grids directory aside to recompute the gridded controls. Existing per-halo files are treated as completed runs. The following commands are for macOS. On Linux use a C++17 compiler and omit the framework flag and Accelerate library name.

```sh
mkdir -p geometry grids mock
python geometry.py 0 1
python grids.py 0 1
python crossing.py
python matched.py
clang++ -O3 -ffast-math -std=c++17 -fPIC -shared transfer.cpp -framework Accelerate -o transfer.so
python spectra.py bench
python mocktest.py 0 1
python aggregate.py
python export_tables.py
python verify_tables.py
python figures.py
```

The two arguments give the starting halo and stride. Run all 100 halos before aggregation. With no per-halo geometry or mock directory the aggregation script reads the supplied combined tables. The spectral benchmark compares the propagation routine with independent matrix exponentials. Geometry uses the same full halo files and extends the extraction to 630 kpc before shell fitting. The public tables omit raw gas cells and the full electron and magnetic profiles.

## Attribution

The simulation is from the [IllustrisTNG Project](https://www.tng-project.org/). Follow the [data release citation guidance](https://www.tng-project.org/data/docs/background/) and credit the original simulation and data release papers when using these products. The comparison with a Gaussian model follows the question studied by [Carenza et al.](https://arxiv.org/abs/2208.04333).
