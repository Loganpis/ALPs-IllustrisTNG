# Analysis for "Photon–Axion-like Particle Conversion in 100 Magnetohydrodynamically Simulated Galaxy Clusters"

This folder holds the code, the derived tables and the figures of the paper by Logan Peschieras and David Marsh. The files outside this folder belong to an earlier, separate analysis.

## Setup

- **Simulations:** 100 clusters from TNG300-1 at redshift 0 (friends-of-friends groups 0 to 99), centered on `GroupPos`. The same clusters in TNG300-2, matched by position, test the resolution.
- **Sightlines:** 4,000 in each cluster for each of three viewing axes and two polarizations, inside an aperture of 200 kpc. The path is 400 kpc in the main analysis, and 200 and 800 kpc in the checks.
- **Gaussian fields:** they have the same mean, covariance and transverse correlation as the simulated field, and pass through the same simulated gas.
- **Calibration:** the same procedure with a Gaussian field in place of the simulation measures the bias, which is divided out.
- **Patchy Gaussian fields:** Gaussian fields multiplied by a random strength with the measured correlation. They test the origin of the excess and the procedure itself.
- **Settings:** 1, 2, 3, 5, 7 and 10 keV for ALP masses of 1e-12 and 2e-12 eV. The averages use 2 to 10 keV and both masses.

## Where each result comes from

| Paper | Script | Table |
|---|---|---|
| Main excess and its variants (Fig. 2, Table 2, appendix table) | `gaussian_fields.py`, calibration in `closure_fields.py` and `closure_cases.py`, collected by `summarize_fields.py` | `field_comparison.json`, `calibrated_excess.csv` |
| TNG300-2 | `gaussian_fields_w.py`, `tests5.py` (own calibration), `strong.py` | `tests.json` |
| Scrambled phases, gas of another position, patchy fields, unpolarized light (Table 1, Fig. 4) | `tests5.py`, `tests6.py`, collected by `summarize_tests.py` and `summarize_tests6.py` | `tests.json`, `tests_unpolarized.json` |
| Cuts of strong and slowly varying fields, unpolarized light in the original field, clusters that contribute | `tests7.py`, `summarize_tests7.py` | `tests_cuts.json` |
| Controls for unpolarized light and at fixed strength (Table 1), sampling at the nearest gas cell, statistics of the constant phase, test of the mock spectra with a known answer | `tests8.py`, `summarize_tests8.py` | `tests_controls.json` |
| Resolution by energy, pooled normalization | `summarize_checks.py` | `checks.json` |
| Strength maps (Fig. 3) | `field_maps.py` | `field_maps.json` |
| Cluster properties (Fig. 5) | `summarize_fields.py` | `field_comparison.json`, `halo_diagnostics.json` |
| Mock spectra (Fig. 6) | `spectra3.py`, `summarize_spectra3.py` | `spectra_unpolarized.json`, `spectra_weak_mixing_check.csv` |
| Poisson check of the detection probability | `reduce_profiles.py`, `noisy_spectra.py`, `closure_noisy.py`, `summarize_noisy.py` | printed |
| ALPro on the most extreme sightlines | `alpro_check.py` | `alpro_extreme.csv` |

## Redraw the figures

This needs no simulation data, only the tables here, Python with NumPy, a LaTeX installation with pgfplots, and `pdftoppm`.

```sh
cd paper/code
T=../tables
python make_figures.py $T/field_comparison.json $T/spectra_unpolarized.json alpro_points.txt figures.tex $T/tests.json $T/field_maps.json
pdflatex figures.tex && pdflatex figures.tex
pdftoppm -r 400 -png figures.pdf fig
```

## Run the analysis from the simulation

1. Download the gas cutouts of the clusters from the [TNG website](https://www.tng-project.org/data/) as `cutout_0.hdf5` to `cutout_99.hdf5`. For TNG300-2, `tables/tng300_2_matches.json` gives the matching groups.
2. Install NumPy, SciPy and h5py. Compile the two C files in `paper/code`:

   ```sh
   gcc -O3 -march=native -shared -fPIC spec.c -o spec.so -lm
   gcc -O3 -march=native -shared -fPIC spec3.c -o spec3.so -lm
   ```

3. Set `CS_WORKDIR` to the folder that holds the scripts. Copy `tables/halo_catalogue.json` to `$CS_WORKDIR/.cache/`, and `tables/halo_diagnostics.json` to `$CS_WORKDIR`.
4. Run the scripts. The text at the top of each one gives its arguments. `START STEP` splits the clusters over several processes. The collecting scripts expect the output in these folders of `$CS_WORKDIR/.cache`:

   | Folder | Written by |
   |---|---|
   | `gf`, `gf2` | `gaussian_fields.py` and `closure_fields.py` for TNG300-1, `gaussian_fields_w.py` for TNG300-2 |
   | `gc` | `closure_cases.py` |
   | `cube` | `cubes.py` (about 4 GB, input for `tests5.py`, `spectra3.py` and `strong.py`) |
   | `t5` | `tests5.py`, `spectra3.py`, `strong.py` |
   | `t6` | `tests6.py`, first with `prep`, then with `uinj` and a last argument of 0.15 |
   | `t7` | `tests7.py` |
   | `t8` | `tests8.py`, which reads the cutouts again |
   | `r3` | `reduce_projections.py` (input for `summarize_checks.py`) |

   Run `summarize_fields.py` before `tests5.py` and `tests8.py`, and `summarize_tests.py` before `tests7.py`, because these tests read the measured strength correlation. The collecting scripts write `results_*.json`. In `tables/`, `results_fields.json` is `field_comparison.json`, `results_tests.json` is `tests.json`, `results_tests6.json` is `tests_unpolarized.json`, `results_tests7.json` is `tests_cuts.json`, `results_tests8.json` is `tests_controls.json`, `results_checks.json` is `checks.json` and `results_spectra3.json` is `spectra_unpolarized.json`.

## Read the tables

- `C` is the calibrated excess, `R` the ratio of the survival functions of TNG and the Gaussian fields, and `R0` the same ratio with a Gaussian field in place of TNG.
- The twelve settings run over the six energies at 1e-12 eV and then at 2e-12 eV. `X` holds the values, `ci` their 95% intervals from resampling the 100 clusters, and `mean` the average over 2 to 10 keV with its interval.
- In `tests.json`, names that end in 1 belong to TNG300-1 and names that end in 2 to TNG300-2, with its own calibration. `field_comparison.json` and `calibrated_excess.csv` still use the calibration of TNG300-1 for TNG300-2, so take TNG300-2 from `tests.json`.
- `inj` holds the patchy Gaussian fields: `true` is the known excess and `recovered` what the full procedure returns.
- `strength` and `shape` in `tests.json` split the excess with rescaled Gaussian fields. This split is biased, and the paper does not use it.
- In `tests_cuts.json`, `p_` is one polarization and `u_` unpolarized light.
- In `tests_controls.json`, `fixed_total` divides unpolarized amplitudes by the total strength of the sightline and `fixed_each` divides each polarization by its own. These runs use their own Gaussian fields, so the TNG values differ slightly from the other tables. In `spectra_known_answer`, `true` is the known difference in percentage points, `raw` the result before the correction and `recovered` the result after it.

## Not included

The simulation cutouts are public but not copied here. The test of the sampling along the path at 2, 1 and 0.5 kpc and the check of the finite-path formula with 16,384 profiles were made with earlier scripts and are not included.
