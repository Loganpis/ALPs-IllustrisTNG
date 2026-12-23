# Photon conversion in 100 TNG300-1 clusters

These files support the plasma, polarization, sampling and calibration tests in the revised manuscript. The sample consists of snapshot 99 friends-of-friends groups 0 through 99. Each cutout is centered on GroupPos. The aperture has radius 200 kpc and the path length is 400 kpc.

## Read the results

- `summary.csv` gives the main unpolarized calculation with plasma (tag plasma), the 1 kpc check at the reference point (fine), and a second quadrature (sobol). The mass column is in units of 10^-12 eV. Energy is in keV. The TNG and fit columns contain probabilities as fractions. R is the ratio of equal-cutout averages. The lo and hi columns are the pointwise 2.5th and 97.5th percentiles over 2,000 cutout resamples.
- `surrogate_summary.csv` gives the 10 keV calibration at the lower mass. P means unpolarized with plasma. Y means y polarization without plasma. Compare the original gridded field (grid) with fields after phase randomization (phase) and after additional RMS rescaling (local). The relative column is the ratio of R on the original grid to R for that ensemble. The intervals resample paired cutouts, conditional on the simulated draws. The hits column totals events over all draws and rays. These events are spatially correlated.
- `draw_check.csv` splits the random draws in half to assess sensitivity to the finite simulation size. `toy_summary.csv` gives circular two-dimensional Gaussian amplitude examples. Here N = 0 indicates independent amplitudes. The correlated cases use N as a geometric proxy. They do not measure the number of independent tail events.
- `resolution.csv` compares longitudinal sampling at 1 and 2 kpc for all twelve settings. The change columns are R(1 kpc)/R(2 kpc) minus one. The underlying TNG simulation is unchanged.
- `single.csv` and `controls.csv` use the earlier GroupPos analysis as a reference. A denotes y polarization without plasma, P in **original.csv and controls.csv only** denotes y with plasma, and prefix M indicates a density cut. The two unpolarized rows without plasma use different numerical quadratures. Use unpolarized0 for the reported value. Cross-check the setup before comparing files.
- `joint_recurrence.csv` counts repeated threshold exceedances over the six energies at the lower mass. The twice columns are fractions. `sump` and `sumsq` are sums over x > 10 at 10 keV. `varsum` includes all sightlines.
- `mask_summary.csv` and `sf.csv` describe the 10 keV joint fit after excluding cells with positive instantaneous star formation rates. `order_check.csv` checks whether flagged indices correspond to dense cells in the original files. The gas row order is assumed to match across requests for the same cutout. The check does not verify individual particle IDs. This mask cannot remove all gas bound to galaxies.

## Reproduce the summaries

Use Python 3.12 and the packages in requirements.txt. Work in a copy of the extracted folder. The following commands use the included compact tables. No TNG credentials or gas files are needed.

```sh
python summarize.py
python splits.py
python curves.py
python scan.py
```

The two PDF figures are produced by curves.py and scan.py. In the per-halo files, obs5 and obs10 are measured survival probabilities. The corresponding fitted columns for five rings are r55 and r510. Resampling pairs complete cutouts, including all draws from a given cutout. The light-gray band in the scan marks the resolution-limited setting. The two propagation prescriptions use their own cutout means.

## Recompute from the TNG cutouts

Run in a separate clean copy. Set TNG_CUTOUTS to the directory containing cutout_0.hdf5 through cutout_99.hdf5. Provide TNG300-1 halo gas Coordinates, MagneticField, Density, ElectronAbundance and Masses with the original cutout headers. halo_catalogue.json, reference.csv and original.csv are inputs from the earlier GroupPos analysis. This release reruns the new tests and uses those earlier tables for comparison.

```sh
mkdir -p data
python profiles.py 0 1
python baseline.py main
python finer.py 0 1
python phase.py 0 1
python more.py 0 1
python toy.py
```

For the additional gas mask, set TNG_API_KEY privately in your environment. The next command requests only StarFormationRate for the same halo IDs from TNG. Allow about 2 GB of downloads. It checks group IDs and gas-array lengths and retains the positive indices locally.

```sh
python gets.py
python verify.py
python masked.py
python summarize.py
python splits.py
python check_tail.py
python validate_run.py
```

To reconstruct the curves from the new profiles, move the included curves.csv out of this working copy before running curves.py. Run scan.py after summarize.py. The phase script evaluates the first four draws for both prescriptions. The more script adds draws 4 through 31 for the unpolarized case. Each realization uses the same phase rotation across the three magnetic components while the electron profile on each sightline stays fixed. The rescaled realization modifies the magnetic power spectrum and does not restore all field-density correlations. Neither ensemble is an exact model of a local Gaussian intracluster field.

These are amplitude and conversion probability calculations. They do not determine an exclusion limit on the ALP coupling. Raw gas cells, the full magnetic field profiles and credentials are excluded.
