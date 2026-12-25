"""One physical sightline sampler for both analyses."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import os

import h5py
import numpy as np
from scipy.spatial import cKDTree

KPC_TO_EVINV = 1.5637e26
GAUSS_TO_EV2 = 1.95e-2
KPC_CM = 3.08567758e21
MSUN_G = 1.98847e33
MP_G = 1.6726219e-24
SCHEMA = "group-pos-sphere400-v2"


@dataclass(frozen=True)
class ProfileConfig:
    n_los: int = 10000
    n_z: int = 200
    b_max_kpc: float = 200.0
    z_half_kpc: float = 200.0
    r_keep_kpc: float = 400.0
    sensitivity_box_kpc: float = 300.0
    r0_kpc: float = 24.0
    n_radial_bins: int = 40
    knn: int = 8
    seed: int = 12345
    mass_eV: float = 1.0e-12
    energies_keV: tuple = (10.0, 25.0, 50.0, 100.0)
    coupling_GeVinv: float = 1.0e-14


def los_grid(cfg):
    dz = 2 * cfg.z_half_kpc / cfg.n_z
    return -cfg.z_half_kpc + (np.arange(cfg.n_z) + 0.5) * dz, dz


def draw_impact_positions(count, cfg, rng):
    impact = cfg.b_max_kpc * np.sqrt(rng.random(count))
    angle = 2 * np.pi * rng.random(count)
    return impact * np.cos(angle), impact * np.sin(angle)


def validate_header(hd, cid):
    def as_text(v):
        return v.decode() if isinstance(v, bytes) else str(v)

    if (
        int(hd["CutoutID"]) != cid
        or as_text(hd["CutoutType"]) != "halo"
        or int(hd["SnapshotNumber"]) != 99
        or as_text(hd["SimulationName"]) != "L205n2500TNG"
        or not np.isclose(float(hd["BoxSize"]), 205000.0)
        or not np.isclose(float(hd["Redshift"]), 0.0, atol=1.0e-6)
        or not np.isclose(float(hd["HubbleParam"]), 0.6774)
    ):
        raise ValueError(
            f"Input {cid} does not match the TNG300-1 halo / snapshot 99 manifest"
        )


N_ENV_BINS = 40
R_KEEP_KPC = 400.0
R0_KPC = 24.0


def rms_envelope(r, by, vol):
    # Volume-weighted rms of B_y in logarithmic radial bins (bin centres as in the main notebook).
    edges = np.logspace(0.0, math.log10(R_KEEP_KPC), N_ENV_BINS + 1)
    cent = 0.5 * (edges[:-1] + edges[1:])
    k = np.digitize(r, edges) - 1
    ok = (k >= 0) & (k < N_ENV_BINS) & np.isfinite(by) & (vol > 0)
    w = np.bincount(k[ok], weights=vol[ok], minlength=N_ENV_BINS)
    s = np.bincount(k[ok], weights=vol[ok] * by[ok] ** 2, minlength=N_ENV_BINS)
    env = np.sqrt(np.divide(s, w, out=np.full(N_ENV_BINS, np.nan), where=w > 0))
    good = np.isfinite(env) & (env > 0)
    if good.sum() < 5:
        raise RuntimeError("too few populated envelope bins")
    return cent[good], env[good]


ANGLES = 2 * np.pi * (np.arange(384) + 0.5) / 384
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=0)


def gaussian_amplitude_fit(amplitude):
    samples = np.stack((amplitude.real, amplitude.imag), axis=1)
    mean = samples.mean(axis=0)
    centered = samples - mean
    covariance = centered.T @ centered / len(samples)
    return mean, covariance


def gaussian_survival(mean, covariance, thresholds, directions=DIRECTIONS):
    """Integrate analytically over the radius and numerically over the angle.

    A real two-vector with covariance C is mu + C**(1/2) R u. In standard
    Gaussian coordinates R**2 has the chi-square(2) law and u is uniform.
    The two roots along each direction delimit where the norm is below x.
    """
    s, v = np.linalg.eigh(covariance)
    if s[0] < -1e-12 * s[-1] or s[-1] <= 0:
        raise ValueError(f"Invalid amplitude covariance {s}")
    offsets = (v * np.sqrt(np.maximum(s, 0))) @ directions
    q = np.sum(offsets**2, axis=0)[:, None]
    p = (mean @ offsets)[:, None]
    t = np.asarray(thresholds)[None, :]
    discriminant = p * p + q * (t - np.dot(mean, mean))
    root = np.sqrt(np.maximum(discriminant, 0))
    floor = np.finfo(float).tiny
    low = np.maximum(0, (-p - root) / np.maximum(q, floor))
    high = np.maximum(0, (-p + root) / np.maximum(q, floor))
    answer = -np.expm1(-0.5 * low * low) + np.exp(-0.5 * high * high)
    return np.where(discriminant <= 0, 1.0, answer).mean(axis=0)
