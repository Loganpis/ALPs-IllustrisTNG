# Photon-to-ALP conversion in IllustrisTNG

**The analysis of the paper is in [paper/](paper).** That folder holds the code, tables and figures of "Photon–Axion-like Particle Conversion in 100 Magnetohydrodynamically Simulated Galaxy Clusters" (Logan Peschieras and David Marsh). It covers 100 clusters from TNG300-1 and the same clusters in TNG300-2, with 4,000 sightlines for each of three viewing axes and two polarizations, covariance-matched and patchy Gaussian fields, and mock X-ray spectra. Start with [paper/README.md](paper/README.md).

Everything outside `paper/` belongs to an earlier, separate analysis with a different setup. Its numbers are not the ones in the paper. The rest of this page describes that earlier analysis.

# Earlier analysis: 10,000 sightlines along one axis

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

## Checks of the rare-event interpretation

Run these commands in the repository root. They use the public tables, without credentials or raw profiles.

```sh
python check_claims.py
python review_summary.py
python residuals.py
```

- **Selection.** The 2,500 randomly sampled sightlines contain no events with x above 10 at the reference point. The two lowest couplings give the same rejection decisions for all 2,500 spectra. Some individual ranks differ. [tail_ids.csv](tail_ids.csv) lists all 147 events in the original field at 10 keV, 400 kpc and mass 10^-12 eV. The selection uses the weak conversion probability and the original mean of each halo. Only 52 of these 147 also cross the threshold in the flattened field.
- **Spectral pairs.** We draw one non-tail sightline per event, without replacement within the same halo and equal-area ring. [spectral_pairs.csv](spectral_pairs.csv) compares the RMS of fractional flux residuals after fitting power laws separately on the 1–10 keV grid and on the 280 energies below 8 keV. [residual_summary.csv](residual_summary.csv) reports medians of the within-pair ratios, including a leave-one-halo-out range. Selected rays and matched comparison rays need not have the same magnetic power.
- **Phase controls.** [tail_spectra.csv](tail_spectra.csv) holds the 147 selected rays and 147 matched rays tested against ordinary one-dimensional phase controls. [selected_spectra.csv](selected_spectra.csv) repeats the test on the 147 extreme rays and requires each control to exceed the same fixed halo threshold. Each ray has 125 accepted phases split into 20 reference, 100 calibration and five validation draws. The same field and selection apply at all couplings. [tail_rates.csv](tail_rates.csv) reports the rejection percentages and paired differences. All spectral intervals here resample the 16 contributing halos 5,000 times and condition on the chosen pairs and phase draws. These are noise-free comparisons and do not yield a limit on the coupling.
- **Field controls.** [smoothing_differences.csv](smoothing_differences.csv) pairs the 10 and 20 kpc results. [path_calibration.csv](path_calibration.csv) uses the four-draw protocol at 400 and 800 kpc. At 800 kpc the 81 by 81 by 400 grid has the same spacing as at 400 kpc. The transverse positions, normalization and cross-fitting procedure are unchanged. Phases have different grids, and we pair halos across lengths. An infinite upper endpoint indicates an unbounded interval. Blank endpoints indicate an undefined bootstrap statistic (including 0/0) or a nonfinite comparison of lengths. At threshold 10, phase randomization without rescaling yields only one event per length in four draws. [path_differences.csv](path_differences.csv) compares direct fitted ratios. [matched_summary.csv](matched_summary.csv) reports six plasma crossing comparisons after matching by halo and ring. Intervals are pointwise.
- **Reproduction from raw inputs.** After the raw input workflow above, run check_claims.py, longtest.py 0 1, tailtest.py 0 1 and review_summary.py in that order. Move spectral_pairs.csv aside before running residuals.py to recompute the pairs. The last two spectral scripts require the compiled propagation library. The long_profiles directory is a private intermediate cache, excluded from version control. The original science inputs, including the TNG cutouts, are unchanged.
