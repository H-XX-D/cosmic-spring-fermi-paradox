#!/usr/bin/env python3
"""Causal Cosmic Spring emergence model driven by empirical Milky Way age-metallicity data.

Loads binned stellar age-metallicity distributions from:
  - Queiroz et al. (2023), APOGEE DR17 + Gaia EDR3 StarHorse (N = 59,155 solar-annulus stars)
  - Casagrande et al. (2011), Geneva-Copenhagen Survey (N = 13,919 FGK stars)

Also retains the earlier smooth 3-piece parametric toy curve solely as an explicit
sensitivity comparison so the effect of replacing synthetic Z(t) with real survey
data is directly observable.
"""

from __future__ import annotations

import json
import math
import os
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")

H0_GYR_INV = 0.06893  # 67.4 km/s/Mpc in Gyr^-1
OMEGA_M = 0.315
OMEGA_L = 0.685
T_TODAY_GYR = 13.80

G0_M_S2 = 9.80665
ISP_HYDROLOX_S = 450.0
VE_HYDROLOX_M_S = ISP_HYDROLOX_S * G0_M_S2
STAGE_INERT_FRAC = 0.08


def load_empirical_catalog(name: str = "apogee_gaia") -> dict:
    if name == "apogee_gaia":
        path = os.path.join(DATA_DIR, "apogee_gaia_age_metallicity.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        bins = raw["bins_solar_annulus"]
        return {"meta": raw, "bins": bins}
    if name == "gcs":
        path = os.path.join(DATA_DIR, "casagrande2011_gcs_age_metallicity.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {"meta": raw, "bins": raw["bins"]}
    raise ValueError(f"Unknown catalog: {name}")


def load_nasa_exoplanets() -> dict:
    """Load the binned NASA Exoplanet Archive M&R launch-difficulty catalog."""
    path = os.path.join(DATA_DIR, "nasa_exoplanets_launch_stats.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def slab_intersection_volume(radius_ly: float, disk_thickness_ly: float = 1000.0) -> float:
    """Exact volume of a sphere of radius R centered on a flat disk slab of thickness H."""
    if radius_ly <= 0.0:
        return 0.0
    half_h = 0.5 * disk_thickness_ly
    if radius_ly <= half_h:
        return (4.0 / 3.0) * math.pi * (radius_ly ** 3)
    return math.pi * disk_thickness_ly * (radius_ly ** 2 - (disk_thickness_ly ** 2) / 12.0)


def grimaldi_galactic_coverage(
    rate_per_yr: float,
    lifetime_yr: float,
    r_det_ly: float,
    r_gal_ly: float = 50000.0,
    disk_thickness_ly: float = 1000.0,
) -> dict:
    """Stationary thin-disk EM shell intersection metrics (Grimaldi 2017; Grimaldi & Marcy 2018).

    Each transmitter active for duration L sweeps a light shell of radial thickness c*L
    through the Galactic disk. For emitters distributed across the disk volume V_gal,
    the expected number of shells currently intersecting Earth within flux horizon
    r_det_ly is N_det = rate_per_yr * lifetime_yr * (V_slab(r_det_ly) / V_gal), and
    P(>=1 intersecting shell) = 1 - exp(-N_det). Note that inside the Milky Way
    (crossing time <= 10^5 yr), L and r_det dominate detectability rather than light
    delay unless the stellar/technological birth ramp changes on <= 10^5 yr scales.
    """
    v_gal = math.pi * (r_gal_ly ** 2) * disk_thickness_ly
    v_det = min(slab_intersection_volume(r_det_ly, disk_thickness_ly), v_gal)
    geom_frac = v_det / v_gal
    n_active_galaxy = rate_per_yr * lifetime_yr
    n_detectable = n_active_galaxy * geom_frac
    p_at_least_one = 1.0 - math.exp(-n_detectable)
    return {
        "rate_per_yr": rate_per_yr,
        "lifetime_yr": lifetime_yr,
        "r_det_ly": r_det_ly,
        "shell_thickness_ly": lifetime_yr,
        "geom_frac": geom_frac,
        "n_active_galaxy": n_active_galaxy,
        "n_detectable": n_detectable,
        "p_at_least_one": p_at_least_one,
    }


def t_to_one_plus_z(t_gyr: float) -> float:
    """Invert flat-LambdaCDM cosmic time t(a) -> 1 + z = 1/a for past and future times."""
    val = math.sinh(1.5 * H0_GYR_INV * math.sqrt(OMEGA_L) * t_gyr)
    a = (val * math.sqrt(OMEGA_M / OMEGA_L)) ** (2.0 / 3.0)
    return 1.0 / a


def psi_madau_dickinson(one_plus_z: float) -> float:
    """Madau & Dickinson (2014) cosmic star formation rate density [M_sun yr^-1 Mpc^-3]."""
    return 0.015 * (one_plus_z ** 2.7) / (1.0 + (one_plus_z / 2.9) ** 5.6)


def sfh_milky_way_disk(t_gyr: float) -> float:
    """Slow-decline Milky Way disk SFH comparison (tau_dep = 15 Gyr)."""
    if t_gyr < 1.0:
        return 0.10 * t_gyr
    return math.exp(-max(t_gyr - 8.5, 0.0) / 15.0)


def metallicity_parametric_toy(t_gyr: float) -> float:
    """Earlier synthetic 3-piece Z(t)/Z_sun curve (retained only for comparison)."""
    if t_gyr < 3.0:
        return 0.05 + 0.05 * (t_gyr / 3.0)
    if t_gyr < 8.5:
        return 0.10 + 0.80 * ((t_gyr - 3.0) / 5.5) ** 1.5
    return 0.90 + 0.20 * (1.0 - math.exp(-(t_gyr - 8.5) / 4.0))


def evaluate_metallicity_track(t_grid: np.ndarray, z_source: str = "apogee_gaia") -> dict:
    """Return Z_50(t), Z_16(t), Z_84(t), and empirical mean f_rocky(t) on t_grid."""
    if z_source in ("apogee_gaia", "gcs"):
        cat = load_empirical_catalog(z_source)
        bins = [b for b in cat["bins"] if b["n"] > 0]
        t_mids = np.array([b["t_mid"] for b in bins], dtype=float)
        z50_b = np.array([b["z_p50"] for b in bins], dtype=float)
        z16_b = np.array([b["z_p16"] for b in bins], dtype=float)
        z84_b = np.array([b["z_p84"] for b in bins], dtype=float)
        frock_b = np.array([b["f_rocky_mean"] for b in bins], dtype=float)
        return {
            "source": z_source,
            "meta": cat["meta"],
            "bins": bins,
            "z50": np.interp(t_grid, t_mids, z50_b),
            "z16": np.interp(t_grid, t_mids, z16_b),
            "z84": np.interp(t_grid, t_mids, z84_b),
            "f_rocky": np.interp(t_grid, t_mids, frock_b),
        }
    if z_source == "parametric_toy":
        z50 = np.array([metallicity_parametric_toy(float(tv)) for tv in t_grid], dtype=float)
        f_rocky = 1.0 / (1.0 + np.exp(-15.0 * (z50 - 0.38)))
        return {
            "source": "parametric_toy",
            "meta": {"source": "Synthetic 3-piece curve (pre-audit baseline)"},
            "bins": [],
            "z50": z50,
            "z16": z50,
            "z84": z50,
            "f_rocky": f_rocky,
        }
    raise ValueError(f"Unknown z_source: {z_source}")


def biological_kernel(dt_gyr: float, mu_bio: float = 4.0, sigma_bio: float = 0.35) -> float:
    """Skewed log-normal biological maturation kernel (onset floor 1.0 Gyr)."""
    if dt_gyr <= 1.0:
        return 0.0
    return (1.0 / (dt_gyr * sigma_bio * math.sqrt(2.0 * math.pi))) * math.exp(
        -((math.log(dt_gyr) - math.log(mu_bio)) ** 2) / (2.0 * sigma_bio ** 2)
    )


def compute_emergence_curve(
    t_grid: np.ndarray,
    z_source: str = "apogee_gaia",
    mu_bio: float = 4.0,
    sigma_bio: float = 0.35,
    sfh_mode: str = "madau_dickinson",
    lgrb_survival_5gyr: float | None = 0.50,
) -> dict:
    """Evaluate strictly causal emergence convolution dN/dt and cumulative fraction."""
    dt = float(t_grid[1] - t_grid[0])
    opz = np.array([t_to_one_plus_z(float(tv)) for tv in t_grid])
    if sfh_mode == "madau_dickinson":
        sfh = np.array([psi_madau_dickinson(float(x)) for x in opz])
    elif sfh_mode == "milky_way_disk":
        sfh = np.array([sfh_milky_way_disk(float(tv)) for tv in t_grid])
    else:
        raise ValueError(f"Unknown sfh_mode: {sfh_mode}")

    z_track = evaluate_metallicity_track(t_grid, z_source=z_source)
    z50 = z_track["z50"]
    f_rocky = z_track["f_rocky"]

    raw_haz = np.array(
        [(psi_madau_dickinson(float(x)) / 0.015) * (0.35 / max(float(zv), 0.05)) ** 1.5 for x, zv in zip(opz, z50)]
    )
    if lgrb_survival_5gyr is None:
        lam = 0.0
    else:
        mask_5 = (t_grid >= 8.8) & (t_grid <= T_TODAY_GYR)
        lam = -math.log(lgrb_survival_5gyr) / float(np.trapezoid(raw_haz[mask_5], t_grid[mask_5]))
    haz = lam * raw_haz
    cum_haz = np.concatenate([[0.0], np.cumsum(0.5 * (haz[:-1] + haz[1:]) * dt)])

    rate = np.zeros_like(t_grid)
    for i, t_now in enumerate(t_grid):
        val = 0.0
        for j in range(i):
            dt_evol = float(t_now - t_grid[j])
            p_surv = math.exp(-(cum_haz[i] - cum_haz[j]))
            val += float(sfh[j] * f_rocky[j]) * p_surv * biological_kernel(dt_evol, mu_bio, sigma_bio) * dt
        rate[i] = val

    max_rate = float(np.max(rate))
    rate_norm = rate / max_rate if max_rate > 0 else rate
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[:-1] + rate[1:]) * dt)])
    cum_norm = cum / float(cum[-1]) if cum[-1] > 0 else cum

    idx_now = int(np.argmin(np.abs(t_grid - T_TODAY_GYR)))
    idx_noon = int(np.argmin(np.abs(t_grid - 3.5)))
    noon_ratio = float(haz[idx_noon] / haz[idx_now]) if haz[idx_now] > 0 else 0.0

    return {
        "t": t_grid,
        "opz": opz,
        "z_track": z_track,
        "haz": haz,
        "cum_haz": cum_haz,
        "lam": lam,
        "noon_hazard_ratio": noon_ratio,
        "rate_norm": rate_norm,
        "cum_norm": cum_norm,
        "t10_rate": float(t_grid[np.where(rate_norm >= 0.10)[0][0]]),
        "t50_rate": float(t_grid[np.where(rate_norm >= 0.50)[0][0]]),
        "t_peak_rate": float(t_grid[int(np.argmax(rate_norm))]),
        "rate_today": float(rate_norm[idx_now]),
        "cum_today": float(cum_norm[idx_now]),
        "t50_cum": float(t_grid[np.where(cum_norm >= 0.50)[0][0]]),
    }


def multistage_payload_fraction(delta_v_m_s: float, n_stages: int, eps: float = STAGE_INERT_FRAC, ve: float = VE_HYDROLOX_M_S) -> float:
    """Exact Tsiolkovsky payload fraction m_pay / m_0 for N equal stages with inert fraction eps."""
    r_stage = math.exp((delta_v_m_s / n_stages) / ve)
    if eps * r_stage >= 1.0:
        return 0.0
    per_stage = (1.0 - eps * r_stage) / (r_stage * (1.0 - eps))
    return float(per_stage ** n_stages)


def compute_exoplanet_catalog() -> list[dict]:
    """Compute realistic 3-stage LEO metrics alongside SSTO limits for catalog targets."""
    targets = [
        {"name": "KOI-314c", "mass": 1.01, "radius": 1.61, "v_esc": 8870.0, "type": "Low-g sub-Earth"},
        {"name": "Earth", "mass": 1.00, "radius": 1.00, "v_esc": 11186.0, "type": "Rocky terrestrial"},
        {"name": "Kepler-452b", "mass": 3.29, "radius": 1.63, "v_esc": 15890.0, "type": "Super-Earth"},
        {"name": "KOI-87 (Super-Earth)", "mass": 3.00, "radius": 1.40, "v_esc": 16400.0, "type": "Super-Earth"},
        {"name": "Kepler-22b (sub-Neptune)", "mass": 9.10, "radius": 2.38, "v_esc": 21900.0, "type": "Probable sub-Neptune"},
    ]
    for p in targets:
        g_rel = p["mass"] / (p["radius"] ** 2)
        v_orb = p["v_esc"] / math.sqrt(2.0)
        dv_leo = v_orb + 1500.0 * math.sqrt(g_rel)
        pay_1stg_leo = multistage_payload_fraction(dv_leo, 1)
        pay_3stg_leo = multistage_payload_fraction(dv_leo, 3)
        p.update({
            "g_rel": g_rel,
            "v_orb": v_orb,
            "dv_leo": dv_leo,
            "ssto_leo_pay_frac": pay_1stg_leo,
            "three_stage_leo_pay_frac": pay_3stg_leo,
            "glow_to_payload_3stg": (1.0 / pay_3stg_leo) if pay_3stg_leo > 0 else float("inf"),
        })
    return targets
