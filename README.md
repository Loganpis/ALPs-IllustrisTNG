# Photon–ALP conversion in 100 simulated galaxy clusters

Code, derived tables and figures of the paper "Photon–Axion-like Particle Conversion in 100 Magnetohydrodynamically Simulated Galaxy Clusters" by Logan Peschieras and David Marsh.

The paper asks whether Gaussian random fields describe photon–ALP conversion in the magnetic fields of galaxy clusters. It compares 100 clusters from the IllustrisTNG simulation TNG300-1 with Gaussian fields that pass through the same gas.

| Result | Value |
|---|---|
| Main case: sightlines above five times the cluster mean, relative to Gaussian fields (unpolarized light, original field, path of 400 kpc, average over 2 to 10 keV) | 1.85 [1.74, 1.97] times as common, and 1.8 to 2.4 depending on the method |
| The same on longer paths | 1.41 [1.32, 1.51] for 800 kpc and 1.18 [1.12, 1.26] for 1,600 kpc, where the ratio before the calibration is 0.95 [0.90, 1.01] |
| The same for a source at the cluster center | 1.14 [1.01, 1.29], and 0.91 [0.82, 1.01] before the calibration |
| The same at lower resolution (TNG300-2) | 1.44 [1.34, 1.55] |
| Diagnostic: sightlines above ten times the mean, one polarization, flattened field | 2.7 [2.5, 3.1] times as common |
| Higher coupling needed to detect the signal on half of the sightlines in mock X-ray spectra (2 to 10 keV) | 2.3% [1.6, 2.9], 3.5% [2.6, 4.4] with a pooled covariance, and 4 to 5% with a simpler reference |
| The same for a Kolmogorov field with the parameters of the Coma cluster, relative to the simulated field | 30% [25, 36], or 10% [6, 14] without the scales below 14 kpc that the simulation does not resolve |

Brackets are 95% intervals from resampling the clusters.

## What is where

| Folder | Content |
|---|---|
| [paper/code](paper/code) | Scripts of the analysis and of the figures |
| [paper/tables](paper/tables) | Derived tables, from which every figure can be redrawn |
| [paper/figures](paper/figures) | Figures of the paper as PNG |
| [earlier_analysis](earlier_analysis) | An older, separate analysis with a different setup. **Its numbers are not those of the paper.** |

## Setup

- **Simulations:** 100 clusters from TNG300-1 at redshift 0 (friends-of-friends groups 0 to 99), centered on `GroupPos`. The same clusters in TNG300-2, matched by position, test the resolution.
- **Sightlines:** 4,000 in each cluster for each of three viewing axes and two polarizations, inside an aperture of 200 kpc. The path is 400 kpc in the main case, and 200, 800 and 1,600 kpc in the checks.
- **Main case and diagnostic:** the main case is unpolarized light in the original field. The flattened field, from which the radial decline is removed, serves as a diagnostic, mostly for one polarization.
- **Gaussian fields:** they have the same mean, covariance and transverse correlation as the simulated field, and pass through the same simulated gas.
- **Calibration:** the same procedure with a Gaussian field in place of the simulation measures the bias, which is divided out.
- **Pooled covariance:** as a cross-check, Gaussian fields with one correlation matrix along the path for the whole cluster, and the mean, the rms field and the link between the two polarizations from each viewing axis. The excess over them is larger.
- **Kolmogorov fields:** wavelengths from 2 to 34 kpc, with the strength profile of the simulation or scaled with the square root of the gas density.
- **Patchy Gaussian fields:** Gaussian fields multiplied by a random strength with the measured correlation. They test the origin of the excess and the procedure itself.
- **Settings:** 1, 2, 3, 5, 7 and 10 keV for ALP masses of 1e-12 and 2e-12 eV. The averages use 2 to 10 keV and both masses.

## Where each result comes from

Figure, table and appendix numbers are those of the 19-page version of the paper.

| Paper | Script | Table |
|---|---|---|
| Main case: excess, tests of its origin, changed setups, smooth reference, recovery of a known excess (Fig. 1 left and middle, Table 2 left, last column of Table 3, Secs. 4.1 to 4.3, Apps. A and B) | `tests13.py` together with `tests12.py`, collected by `summarize_tests13.py` | `tests_main_case.json` |
| Main case on paths of 800 and 1,600 kpc (Table 2), Kolmogorov fields with and without the refit (Sec. 4.4) | `tests12.py`, `summarize_tests12.py` | `tests_original_field.json` |
| Mock spectra with the pooled covariance over 2 to 10 keV (Sec. 4.4, App. C) | `tests13b.py`, `summarize_tests13.py` | `tests_main_case.json` |
| Example of a conversion probability and of a mock spectrum (Fig. 3 left and middle) | `example_spectra.py` | `example_spectra.json` |
| One polarization in the flattened field (Fig. 1 right, Table 2 right) | `gaussian_fields.py`, calibration in `closure_fields.py` and `closure_cases.py`, collected by `summarize_fields.py` | `field_comparison.json`, `calibrated_excess.csv` |
| TNG300-2 | `gaussian_fields_w.py`, `tests5.py` (own calibration), `strong.py` | `tests.json` |
| Scrambled phases, gas of another position, patchy fields, unpolarized light, all in the flattened field (Table 3) | `tests5.py`, `tests6.py`, collected by `summarize_tests.py` and `summarize_tests6.py` | `tests.json`, `tests_unpolarized.json` |
| Cuts of strong and slowly varying fields (App. B), an earlier run of unpolarized light in the original field, clusters that contribute | `tests7.py`, `summarize_tests7.py` | `tests_cuts.json` |
| Controls for unpolarized light and at fixed strength, sampling at the nearest gas cell, statistics of the constant phase, test of the mock spectra with a known answer | `tests8.py`, `summarize_tests8.py` | `tests_controls.json` |
| Table 3 with one set of Gaussian fields, flattened field, patchy fields at fixed strength, pairing of the two polarizations (App. B), field strength and rotation measures (Discussion) | `tests9.py`, `tests9b.py`, `summarize_tests9.py` | `tests_patchy_controls.json` |
| Mock spectra over 2 to 10 keV, ideal template search, Kolmogorov fields without small scales (Fig. 3 right, Sec. 4.4, App. C) | `tests11.py`, `summarize_tests11.py` | `tests_band_linked_compact.json` |
| Pooled covariance (Table 4), calibration on compact patches (App. A.2), exact plasma-frequency coefficient (App. A.1) | `tests11b.py`, `summarize_tests11.py` | `tests_band_linked_compact.json` |
| Mock spectra with a simpler pooled covariance over 1 to 10 keV (App. C), earlier runs of the Kolmogorov fields | `tests10.py`, `tests10b.py`, `tests10c.py`, `tests10d.py`, `summarize_tests10.py` | `tests_kolmogorov_pooled.json` |
| Resolution by energy, pooled normalization | `summarize_checks.py` | `checks.json` |
| Strength maps (Fig. 2) | `field_maps.py` | `field_maps.json` |
| Cluster properties (Sec. 4.3) | `summarize_fields.py` | `field_comparison.json`, `halo_diagnostics.json` |
| Mock spectra over 1 to 10 keV and tests of the method (App. C) | `spectra3.py`, `summarize_spectra3.py` | `spectra_unpolarized.json`, `spectra_weak_mixing_check.csv` |
| Poisson check of the detection probability | `reduce_profiles.py`, `noisy_spectra.py`, `closure_noisy.py`, `summarize_noisy.py` | printed |
| Sampling along the path at 2, 1 and 0.5 kpc, and the formula for a finite path (App. A.1) | `numerical_checks.py` | `numerical_checks.json` |
| ALPro on 1,080 randomly drawn pairs (Sec. 2.2) | `alpro_random.py`, sightlines from `tests9.py` | `alpro_random.csv` |
| ALPro on the most extreme sightlines | `alpro_check.py` | `alpro_extreme.csv` |

## Redraw the figures

This needs no simulation data, only the tables here, Python with NumPy, a LaTeX installation with pgfplots, and `pdftoppm`.

```sh
cd paper/code
T=../tables
python make_figures.py $T/field_comparison.json $T/spectra_unpolarized.json alpro_points.txt figures.tex $T/tests.json $T/field_maps.json
pdflatex figures.tex && pdflatex figures.tex
pdftoppm -r 400 -png figures.pdf fig

# Figures 1 and 3
python make_figures13.py $T/field_comparison.json $T/tests_band_linked_compact.json $T/tests_main_case.json $T/example_spectra.json figures13.tex
pdflatex figures13.tex && pdflatex figures13.tex
pdftoppm -r 400 -png figures13.pdf fig13
```

The paper uses `fig_excess.png`, `fig_field.png` and `fig_spectra.png`. `make_figures12.py` draws Figures 1 and 3 of release v1.3. The other figures belong to a longer, earlier version.

## Run the analysis from the simulation

1. Download the gas cutouts of the clusters from the [TNG website](https://www.tng-project.org/data/) as `cutout_0.hdf5` to `cutout_99.hdf5`. For TNG300-2, `paper/tables/tng300_2_matches.json` gives the matching groups.
2. Install the packages with `pip install -r requirements.txt`. Compile the two C files in `paper/code`:

   ```sh
   gcc -O3 -march=native -shared -fPIC spec.c -o spec.so -lm
   gcc -O3 -march=native -shared -fPIC spec3.c -o spec3.so -lm
   ```

3. Set `CS_WORKDIR` to the folder that holds the scripts. Copy `paper/tables/halo_catalogue.json` to `$CS_WORKDIR/.cache/`, and `paper/tables/halo_diagnostics.json` to `$CS_WORKDIR`.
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
   | `r9t` | `tests9.py`, `tests9b.py` |
   | `k10` | `tests10.py`, `tests10b.py`, `tests10c.py`, `tests10d.py` |
   | `k11` | `tests11.py`, `tests11b.py` |
   | `p12` | `tests12.py`, which reads the cutouts again |
   | `r13` | `tests13.py`, which reads the cutouts of both simulations |
   | `r13b` | `tests13b.py` |
   | `t9` | `numerical_checks.py` (its `collect` mode writes the table) |
   | `r3` | `reduce_projections.py` (input for `summarize_checks.py`) |

   Run `summarize_fields.py` before `tests5.py`, `tests8.py`, `tests9.py`, `tests10.py`, `tests11b.py`, `tests12.py` and `tests13.py`, and `summarize_tests.py` before `tests7.py`, because these tests read the measured strength correlation. `summarize_tests13.py` needs the output of `tests12.py`, `tests13.py` and `tests13b.py`. The collecting scripts write `results_*.json`. In `paper/tables/`, `results_fields.json` is `field_comparison.json`, `results_tests.json` is `tests.json`, `results_tests6.json` is `tests_unpolarized.json`, `results_tests7.json` is `tests_cuts.json`, `results_tests8.json` is `tests_controls.json`, `results_tests9.json` is `tests_patchy_controls.json`, `results_tests10.json` is `tests_kolmogorov_pooled.json`, `results_tests11.json` is `tests_band_linked_compact.json`, `results_tests12.json` is `tests_original_field.json`, `results_tests13.json` is `tests_main_case.json`, `results_checks.json` is `checks.json` and `results_spectra3.json` is `spectra_unpolarized.json`.

## Read the tables

- `C` is the calibrated excess (written as a script E in the paper), `R` the ratio of the survival functions of TNG and the Gaussian fields, and `R0` the same ratio with a Gaussian field in place of TNG.
- The twelve settings run over the six energies at 1e-12 eV and then at 2e-12 eV. `X` holds the values, `ci` their 95% intervals from resampling the 100 clusters, and `mean` the average over 2 to 10 keV with its interval.
- In `tests.json`, names that end in 1 belong to TNG300-1 and names that end in 2 to TNG300-2, with its own calibration. `field_comparison.json` and `calibrated_excess.csv` still use the calibration of TNG300-1 for TNG300-2, so take TNG300-2 from `tests.json`.
- `inj` holds the patchy Gaussian fields: `true` is the known excess and `recovered` what the full procedure returns.
- `strength` and `shape` in `tests.json` split the excess with rescaled Gaussian fields. This split is biased, and the paper does not use it.
- In `tests_cuts.json`, `p_` is one polarization and `u_` unpolarized light.
- In `tests_patchy_controls.json`, `table1` holds the values of Table 3 for the flattened field. `each` divides each polarization by its own field strength, and `known` is the true value for patchy fields. In `pairing_5`, `own` uses the two polarizations of the same sightline and `mix` pairs them from different sightlines.
- In `tests_kolmogorov_pooled.json`, each entry holds a value and its 95% interval. `tng_over_kol0` and `tng_over_kol1` compare the simulation with Kolmogorov fields that have its strength profile or follow the gas density. `p` is one polarization, `u` unpolarized light, and the number is the threshold. `origin` uses a simpler pooled covariance with zero mean and independent polarizations, which overstates the excess for unpolarized light (4.9), so Table 4 comes from `tests_band_linked_compact.json`. `partial` holds the test on 25 clusters, and `spectra_pooled` the mock spectra with the pooled covariance. `nu88` is the goodness-of-fit test and `nu1` the ideal template search. The `pooled` entries inside `nu88` and `nu1` are an earlier version with a less exact normalization, which the paper does not use.
- In `tests_band_linked_compact.json`, `linked_` holds Table 4 for the flattened (`f`) and original (`o`) field: `tng` is calibrated, `tng_raw` is not, and `pf` and `ut` are at fixed field strength. `compact_` compares the true excess of compact patches with what the procedure recovers. `plasma_` compares the coefficient 3.69 of the code with the exact 3.713. The entries `1-10_` and `2-10_` are the mock spectra in both energy ranges, and `kol_resolved` is the Kolmogorov field with wavelengths of 14 to 34 kpc.
- In `tests_main_case.json`, `main` holds the main case from two runs with new Gaussian fields together (six fields, four for the calibration). In `cases`, `o4_` is the first run and `main_` the second, and `L200_`, `center_`, `nodense_`, `scaled_`, `res2_` and `const_` are the 200 kpc path, the source at the center, no dense gas, the scaled aperture, TNG300-2 and the constant phase. `tng` is calibrated and `raw` is not. In `origin`, `scr` shifts the phases of both polarizations together and `sci` independently, and `ue` is at fixed converting power. `smooth` compares with a spherically symmetric Gaussian field, for the flattened (`sf`) and original (`so`) field. In `known`, `true` is the known excess, `r` what the ring covariance returns and `l` what the pooled covariance returns. `patchy_share` is the part of the excess above one that the patchy fields reproduce.
- In `tests_original_field.json`, `o4`, `o8` and `o16` are paths of 400, 800 and 1,600 kpc, `p` is one polarization, `u` unpolarized light, `pf` and `ut` the same at fixed field strength, and the number is the threshold. `tng` is calibrated and `raw` is not, `scr`, `swap` and `pat` are the scrambled phases, the gas of another position and the patchy fields, and `share` gives percent of all sightlines. The values for 400 kpc are the first run only. In `kol`, `refit`, `norm` and `known` stand for a fitted power law, a free normalization only, and a known source spectrum.
- In `numerical_checks.json`, `grid` compares the mean conversion power and the tail on grids of 2, 1 and 0.5 kpc, and `path` compares 16,384 drawn Gaussian profiles per cluster with the formula. `z_all_clusters` is their difference in standard errors, for thresholds 1, 3, 5 and 10.
- In `tests_controls.json`, `fixed_total` divides unpolarized amplitudes by the total strength of the sightline and `fixed_each` divides each polarization by its own. These runs use their own Gaussian fields, so the TNG values differ slightly from the other tables. In `spectra_known_answer`, `true` is the known difference in percentage points, `raw` the result before the correction and `recovered` the result after it.

## Not included

The simulation cutouts are public but not copied here. The sightline profiles that `alpro_check.py` reads are cut from them and are not included either, but its result is in `alpro_extreme.csv`. Those for `alpro_random.py` are in `alpro_random_input.npz`.

## AI disclosure

Most of the code in `paper/code` was written and run with the AI assistant Claude (model Opus 5.6, Anthropic), starting from the authors' own notebooks and following their instructions. The figures were produced in the same way from the computed data. The paper describes this in its AI disclosure, with the checks of the calculations.

## License and credit

The code is under the [MIT license](LICENSE). The tables and figures are under [CC BY 4.0](LICENSE-DATA.md). Please cite the paper when you use them.

The simulations are from the [IllustrisTNG project](https://www.tng-project.org/). Please also follow its [citation guidance](https://www.tng-project.org/data/docs/background/).
