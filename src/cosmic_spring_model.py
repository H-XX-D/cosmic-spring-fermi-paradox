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
    if name == "gcs_mh_salaris":
        path = os.path.join(DATA_DIR, "casagrande2011_gcs_age_metallicity.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {"meta": raw, "bins": raw["bins_mh_salaris"]}
    raise ValueError(f"Unknown catalog: {name}")


def load_nasa_exoplanets() -> dict:
    """Load the binned NASA Exoplanet Archive M&R launch-difficulty catalog."""
    path = os.path.join(DATA_DIR, "nasa_exoplanets_launch_stats.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_kepler_dr25() -> dict:
    """Load the geometric-transit-debiased Kepler DR25 KOI launch-difficulty census."""
    path = os.path.join(DATA_DIR, "kepler_dr25_launch_stats.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_apogee_astronn_radial() -> dict:
    """Load full-disk APOGEE DR17 astroNN binned age-metallicity across Galactocentric radii."""
    path = os.path.join(DATA_DIR, "apogee_dr17_astronn_radial.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_hsu2019_fgk() -> dict:
    """Load Hsu et al. (2019) full MES+vetting-corrected FGK Kepler occurrence stats."""
    path = os.path.join(DATA_DIR, "hsu2019_fgk_launch_stats.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def bhat_iss_cw_broadening(
    dm_pc_cm3: float,
    d_kpc: float,
    nu_ghz: float = 1.42,
    v_perp_km_s: float = 40.0,
) -> dict:
    """Compute diffractive ISS scatter time & CW spectral broadening (Bhat+2004; Cordes & Lazio 1991).

    Standard L-band (1.42 GHz) off-plane paths (DM <= 600 pc cm^-3) yield sub-0.1 Hz CW broadening
    (< 2.79 Hz Breakthrough Listen turboSETI resolution, consistent with Brzycki et al. 2023),
    while extreme Galactic Center DM (~1500+ pc cm^-3) reaches Hz-scale broadening alongside
    temporal diffractive scintillation modulation.
    """
    log_dm = math.log10(max(dm_pc_cm3, 1.0))
    log_tau_ms = -6.59 + 0.129 * log_dm + 1.02 * (log_dm ** 2) - 3.86 * math.log10(nu_ghz)
    tau_scatt_s = (10.0 ** log_tau_ms) * 1.0e-3
    d_m = max(d_kpc, 1.0e-3) * 3.08568e19
    c_m_s = 2.99792458e8
    theta_scatt_rad = math.sqrt(2.0 * c_m_s * tau_scatt_s / d_m)
    lam_m = c_m_s / (nu_ghz * 1.0e9)
    l_diff_m = lam_m / max(2.0 * math.pi * theta_scatt_rad, 1e-30)
    dt_diff_s = l_diff_m / max(v_perp_km_s * 1.0e3, 1.0)
    dv_sb_hz = 1.0 / max(2.0 * math.pi * dt_diff_s, 1e-30)
    return {
        "dm_pc_cm3": dm_pc_cm3,
        "d_kpc": d_kpc,
        "tau_scatt_ms": tau_scatt_s * 1.0e3,
        "dt_diff_s": dt_diff_s,
        "dv_sb_hz": dv_sb_hz,
    }


def seti_upper_bound_limits() -> dict:
    """Empirical 95% Poisson & 1/N_* limits from Breakthrough Listen & thin-disk geometry.

    Targeted local bounds (Enriquez et al. 2017; Price et al. 2020) constrain narrowband CW
    transmitters via f_95 = -ln(0.05) / N_obs. Extended Gaia DR2 bycatch counts come verbatim
    from Wlodarczyk-Sroka, Garrett & Siemion (2020, MNRAS 498, 5720; arXiv:2006.09756):
      - 50 pc: N_* = 1,513 (+9/-7) at EIRP >= 1e13 W (1/N_* < 0.0660%; 95% Poisson < 0.198%)
      - 200 pc MS: N_* = 1,931 at >= 2.5e14 W (all-class published 1/N_* < 0.039%)
      - 1 kpc MS: N_* = 19,011 at >= 7.2e15 W (1/N_* < 0.005%)
      - 10 kpc GBT shell: N_* = 249,734 at >= 1e17 W (Table 2); full Gaia sample N_* = 288,315
        at >= 7.1e17 W (published 1/N_* ~ 0.0003%; 95% Poisson < 0.00104%).
    """
    targeted = []
    for s in (
        {"label": "Enriquez+2017 (GBT 1.1-1.9 GHz, 50 pc)", "n_obs": 692, "eirp_w": 1.0e13, "r_sample_ly": 163.0},
        {"label": "Price+2020 (GBT+Parkes 1.10-3.45 GHz, 50 pc)", "n_obs": 1327, "eirp_w": 2.0e12, "r_sample_ly": 163.0},
        {"label": "Wlodarczyk-Sroka+2020 (BL Gaia 50 pc)", "n_obs": 1513, "eirp_w": 1.0e13, "r_sample_ly": 163.0, "published_1_over_n_pct": 0.0660},
        {"label": "Wlodarczyk-Sroka+2020 (BL Gaia 200 pc MS)", "n_obs": 1931, "eirp_w": 2.5e14, "r_sample_ly": 652.0, "published_1_over_n_pct": 0.052},
        {"label": "Wlodarczyk-Sroka+2020 (BL Gaia 1 kpc MS, ISS caveat)", "n_obs": 19011, "eirp_w": 7.2e15, "r_sample_ly": 3262.0, "published_1_over_n_pct": 0.005},
        {"label": "Wlodarczyk-Sroka+2020 (BL GBT >=1e17 W shell, ISS)", "n_obs": 249734, "eirp_w": 1.0e17, "r_sample_ly": 16300.0},
        {"label": "Wlodarczyk-Sroka+2020 (All Gaia 10 kpc, ISS caveat)", "n_obs": 288315, "eirp_w": 7.1e17, "r_sample_ly": 32616.0, "published_1_over_n_pct": 0.00035},
    ):
        targeted.append({**s, "f95_upper": -math.log(0.05) / float(s["n_obs"])})

    extragalactic = {
        "label": "Griffith+2015 (G-HAT WISE Type III gamma>0.85)",
        "n_galaxies": 100000,
        "f95_upper_per_galaxy": -math.log(0.05) / 100000.0,
    }

    volume_horizons = []
    for r_det in (500.0, 1000.0, 5000.0, 15000.0, 50000.0):
        g = grimaldi_galactic_coverage(1.0, 1.0, r_det)
        max_ndot_L = -math.log(0.05) / g["geom_frac"]
        eirp_scaled = 2.0e12 * ((r_det / 163.0) ** 2)
        volume_horizons.append({
            "r_det_ly": r_det,
            "geom_frac": g["geom_frac"],
            "eirp_floor_w": eirp_scaled,
            "max_active_mw_95": max_ndot_L,
        })
    iss_regimes = {
        "1kpc_offplane_dm30": bhat_iss_cw_broadening(30.0, 1.0),
        "10kpc_midplane_dm600": bhat_iss_cw_broadening(600.0, 10.0),
        "galcenter_extreme_dm1800": bhat_iss_cw_broadening(1800.0, 8.2),
    }
    return {
        "targeted": targeted,
        "extragalactic": extragalactic,
        "volume_horizons": volume_horizons,
        "iss_regimes": iss_regimes,
    }


def horizon_truncation_audit() -> list[dict]:
    """Compare cumulative emergence today across t_max = 25 Gyr vs 60 Gyr truncation."""
    rows = []
    for tmax, npts in ((25.0, 500), (60.0, 1200)):
        tg = np.linspace(0.1, tmax, npts)
        md = compute_emergence_curve(tg, z_source="apogee_gaia", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.50)
        mw = compute_emergence_curve(tg, z_source="apogee_gaia", sfh_mode="milky_way_disk", lgrb_survival_5gyr=0.50)
        rows.append({"t_max_gyr": tmax, "md14_cum_today": md["cum_today"], "mw_disk_cum_today": mw["cum_today"]})
    return rows


def biological_kernel_powerlaw(dt_gyr: float, n_steps: int = 3, tau_hab_gyr: float = 10.0) -> float:
    """Carter-Spiegel-Turner-Kipping hard-step polynomial kernel ~ dt^n on (1, tau_hab]."""
    if dt_gyr <= 1.0 or dt_gyr > tau_hab_gyr:
        return 0.0
    norm = (tau_hab_gyr ** (n_steps + 1) - 1.0) / float(n_steps + 1)
    return (dt_gyr ** n_steps) / norm


def rgb_visibility_weight(tau_age_gyr: float) -> float:
    """Chabrier IMF fraction of stars born tau_age_gyr ago currently in subgiant/RGB box [tau_MS, 1.15*tau_MS]."""
    m_g, xi, tau_ms = chabrier_imf_grid(0.08, 100.0, 400)
    alive_rgb = (tau_ms <= tau_age_gyr) & (tau_age_gyr <= 1.15 * tau_ms)
    return max(float(np.trapezoid(xi * alive_rgb, np.log(m_g))), 1.0e-5)


def moe19_binary_survival(feh: float, s_bin_close: float = 0.34) -> tuple[float, float]:
    """Moe, Kratter & Badenes (2019, ApJ 875, 61) close binary fraction F_close([Fe/H]) & planet-host survival.

    Interpolates bias-corrected close binary fraction (a < 10 AU, P < 10^4 d):
      [Fe/H] = (-3.0, -1.0, -0.2, +0.5) -> F_close = (0.53, 0.40, 0.24, 0.10)
    combined with Kraus et al. (2016) close-binary planet suppression s_bin_close = 0.34.
    """
    f_close = float(np.interp(feh, [-3.0, -1.0, -0.2, 0.5], [0.53, 0.40, 0.24, 0.10]))
    return f_close, (1.0 - f_close) + f_close * s_bin_close


def _zone_empirical_sfh(t_grid: np.ndarray, bins: list[dict], rgb_corr: bool = False) -> np.ndarray:
    """Normalized observed star-formation history inside [0, 13.8 Gyr] from radial astroNN age counts."""
    t_b = np.array([b["t_mid"] for b in bins], dtype=float)
    if rgb_corr:
        weights = np.array([rgb_visibility_weight(max(0.5, T_TODAY_GYR - float(b["t_mid"]))) for b in bins], dtype=float)
        raw_c = np.array([float(b["n"]) / wc for b, wc in zip(bins, weights)], dtype=float)
    else:
        raw_c = np.array([float(b["n"]) for b in bins], dtype=float)
    tot = max(float(np.sum(raw_c)), 1.0)
    n_b = raw_c / tot
    sfh_obs = np.where(t_grid <= T_TODAY_GYR, np.interp(t_grid, t_b, n_b), 0.0)
    norm = float(np.trapezoid(sfh_obs[t_grid <= T_TODAY_GYR], t_grid[t_grid <= T_TODAY_GYR]))
    return sfh_obs / max(norm, 1e-12)


def _evaluate_zone_emergence(
    t_grid: np.ndarray,
    bins: list[dict],
    sigma_rel: float,
    lam_solar: float,
    sfh_birth: np.ndarray,
    sfh_haz_norm: np.ndarray,
    mu_bio: float = 4.0,
    sigma_bio: float = 0.35,
) -> dict:
    valid_bins = [b for b in bins if b["n"] > 0]
    t_mids = np.array([b["t_mid"] for b in valid_bins], dtype=float)
    z50 = np.interp(t_grid, t_mids, np.array([b["z_p50"] for b in valid_bins], dtype=float))
    f_rocky = np.interp(t_grid, t_mids, np.array([b["f_rocky_mean"] for b in valid_bins], dtype=float))
    dt = float(t_grid[1] - t_grid[0])

    raw_haz = np.array(
        [float(sh) * (0.35 / max(float(zv), 0.05)) ** 1.5 for sh, zv in zip(sfh_haz_norm, z50)]
    )
    haz = lam_solar * sigma_rel * raw_haz
    cum_haz = np.concatenate([[0.0], np.cumsum(0.5 * (haz[:-1] + haz[1:]) * dt)])

    rate_raw = np.zeros_like(t_grid)
    for i, t_now in enumerate(t_grid):
        val = 0.0
        for j in range(i):
            dt_evol = float(t_now - t_grid[j])
            p_surv = math.exp(-(cum_haz[i] - cum_haz[j]))
            val += float(sfh_birth[j] * f_rocky[j]) * p_surv * biological_kernel(dt_evol, mu_bio, sigma_bio) * dt
        rate_raw[i] = val

    cum_raw = np.concatenate([[0.0], np.cumsum(0.5 * (rate_raw[:-1] + rate_raw[1:]) * dt)])
    idx_now = int(np.argmin(np.abs(t_grid - T_TODAY_GYR)))
    i2 = int(np.argmin(np.abs(t_grid - 2.0)))
    i6 = int(np.argmin(np.abs(t_grid - 6.0)))
    i92 = int(np.argmin(np.abs(t_grid - 9.2)))
    i132 = int(np.argmin(np.abs(t_grid - 13.2)))
    return {
        "p_surv_4gyr_early": math.exp(-float(cum_haz[i6] - cum_haz[i2])),
        "p_surv_4gyr_earth": math.exp(-float(cum_haz[i132] - cum_haz[i92])),
        "cum_per_star_today_raw": float(cum_raw[idx_now]),
        "area_yield_today_raw": sigma_rel * float(cum_raw[idx_now]),
        "rate_today_raw": float(rate_raw[idx_now]),
        "t_peak_rate": float(t_grid[int(np.argmax(rate_raw))]),
    }


def compute_radial_ghz_profiles(
    t_grid: np.ndarray,
    r_scale_kpc: float = 2.6,
    lgrb_survival_5gyr_solar: float = 0.50,
    sample_cut: str = "full",
    sfh_mode: str = "md14_uniform",
    metallicity_scale: str = "feh",
    moe_binary_corr: bool = False,
) -> list[dict]:
    """Evaluate radial Milky Way Habitable Zone profiles across 7 APOGEE DR17 astroNN zones.

    Couples empirical zone age-metallicity distributions with an exponential thin-disk
    stellar surface density Sigma(R) ~ exp(-(R - R_sun)/R_d) (R_d = 2.6 kpc, R_sun = 8.2 kpc)
    calibrated so the Solar Annulus zone (7-9 kpc) reproduces 5-Gyr survival = 0.50
    over 8.8-13.8 Gyr.
      - sfh_mode='md14_uniform', 'empirical_inside_out', or 'empirical_inside_out_rgb'.
      - metallicity_scale='feh' vs 'mh_salaris' ([alpha/Fe] Salaris 1993 harmonized [M/H]).
      - moe_binary_corr applies Moe, Kratter & Badenes (2019) [Fe/H] close-binary survival.
    """
    rad_data = load_apogee_astronn_radial()
    zones = rad_data["radial_zones"] if sample_cut == "full" else rad_data["sensitivity_cuts"][sample_cut]["zones"]
    bin_key = "bins" if metallicity_scale == "feh" else "bins_mh_salaris"
    opz = np.array([t_to_one_plus_z(float(tv)) for tv in t_grid])
    md_sfh = np.array([psi_madau_dickinson(float(x)) for x in opz])
    idx_now = int(np.argmin(np.abs(t_grid - T_TODAY_GYR)))

    solar_zone = next(z for z in zones if z["key"] == "solar_annulus")
    vb_sol = [b for b in solar_zone[bin_key] if b["n"] > 0]
    t_sol = np.array([b["t_mid"] for b in vb_sol], dtype=float)
    z50_sol = np.interp(t_grid, t_sol, np.array([b["z_p50"] for b in vb_sol], dtype=float))
    if sfh_mode in ("empirical_inside_out", "empirical_inside_out_rgb"):
        rgb_flag = sfh_mode == "empirical_inside_out_rgb"
        sfh_sol = _zone_empirical_sfh(t_grid, solar_zone[bin_key], rgb_corr=rgb_flag)
        sfh_sol_ref = float(sfh_sol[idx_now])
        sol_haz_sfh = sfh_sol / max(sfh_sol_ref, 1e-12)
    elif sfh_mode == "md14_uniform":
        rgb_flag = False
        sol_haz_sfh = md_sfh / 0.015
    else:
        raise ValueError(f"Unknown radial sfh_mode: {sfh_mode}")

    raw_haz_sol = np.array(
        [float(sh) * (0.35 / max(float(zv), 0.05)) ** 1.5 for sh, zv in zip(sol_haz_sfh, z50_sol)]
    )
    mask_5 = (t_grid >= 8.8) & (t_grid <= T_TODAY_GYR)
    lam_solar = -math.log(lgrb_survival_5gyr_solar) / float(np.trapezoid(raw_haz_sol[mask_5], t_grid[mask_5]))

    results = []
    solar_per_star = None
    solar_area_yield = None
    solar_ring_yield = None
    for z in zones:
        r_mid = float(z["r_mid_kpc"])
        sigma_rel = math.exp(-(r_mid - 8.20) / r_scale_kpc)
        z_bins = z[bin_key]
        if sfh_mode in ("empirical_inside_out", "empirical_inside_out_rgb"):
            sfh_z = _zone_empirical_sfh(t_grid, z_bins, rgb_corr=rgb_flag)
            sfh_haz_z = sfh_z / max(sfh_sol_ref, 1e-12)
        else:
            sfh_z = md_sfh
            sfh_haz_z = sol_haz_sfh
        ev = _evaluate_zone_emergence(t_grid, z_bins, sigma_rel, lam_solar, sfh_z, sfh_haz_z)
        s_bin = moe19_binary_survival(float(z["feh_p50"]))[1] if moe_binary_corr else 1.0
        cum_ps = ev["cum_per_star_today_raw"] * s_bin
        area_y = ev["area_yield_today_raw"] * s_bin
        ev_scaled = {
            **ev,
            "cum_per_star_today_raw": cum_ps,
            "area_yield_today_raw": area_y,
            "s_bin_moe19": s_bin,
        }
        rec = {
            "key": z["key"],
            "label": z["label"],
            "r_mid_kpc": r_mid,
            "n": z["n"],
            "feh_p50": z["feh_p50"],
            "mh_salaris_p50": z.get("mh_salaris_p50", z["feh_p50"]),
            "frac_above_zcrit_all": z["frac_above_zcrit_all"] if metallicity_scale == "feh" else z.get("frac_above_zcrit_mh_all", z["frac_above_zcrit_all"]),
            "sigma_rel": sigma_rel,
            "ring_yield_raw": r_mid * area_y,
            **ev_scaled,
        }
        if z["key"] == "solar_annulus":
            solar_per_star = rec["cum_per_star_today_raw"]
            solar_area_yield = rec["area_yield_today_raw"]
            solar_ring_yield = rec["ring_yield_raw"]
        results.append(rec)

    for rec in results:
        rec["rel_per_star_vs_solar"] = rec["cum_per_star_today_raw"] / solar_per_star
        rec["rel_area_yield_vs_solar"] = rec["area_yield_today_raw"] / solar_area_yield
        rec["rel_ring_yield_vs_solar"] = rec["ring_yield_raw"] / solar_ring_yield
    return results


def sweep_biological_clock(
    t_grid: np.ndarray,
    z_source: str = "apogee_gaia",
    sfh_mode: str = "madau_dickinson",
    lgrb_survival_5gyr: float | None = 0.50,
) -> list[dict]:
    """Parameter sweep over uncalibrated biological lag (log-normal and hard-step priors)."""
    dt = float(t_grid[1] - t_grid[0])
    opz = np.array([t_to_one_plus_z(float(tv)) for tv in t_grid])
    sfh = np.array(
        [psi_madau_dickinson(float(x)) for x in opz]
        if sfh_mode == "madau_dickinson"
        else [sfh_milky_way_disk(float(tv)) for tv in t_grid]
    )
    z_track = evaluate_metallicity_track(t_grid, z_source=z_source)
    z50, f_rocky = z_track["z50"], z_track["f_rocky"]
    raw_haz = np.array(
        [(psi_madau_dickinson(float(x)) / 0.015) * (0.35 / max(float(zv), 0.05)) ** 1.5 for x, zv in zip(opz, z50)]
    )
    mask_5 = (t_grid >= 8.8) & (t_grid <= T_TODAY_GYR)
    lam = 0.0 if lgrb_survival_5gyr is None else -math.log(lgrb_survival_5gyr) / float(np.trapezoid(raw_haz[mask_5], t_grid[mask_5]))
    haz = lam * raw_haz
    cum_haz = np.concatenate([[0.0], np.cumsum(0.5 * (haz[:-1] + haz[1:]) * dt)])
    idx_now = int(np.argmin(np.abs(t_grid - T_TODAY_GYR)))

    specs = [
        ("Log-normal (mu=1.5 Gyr, sig=0.35)", lambda dt_v: biological_kernel(dt_v, 1.5, 0.35)),
        ("Log-normal (mu=2.5 Gyr, sig=0.35)", lambda dt_v: biological_kernel(dt_v, 2.5, 0.35)),
        ("Baseline Log-normal (mu=4.0, sig=0.35)", lambda dt_v: biological_kernel(dt_v, 4.0, 0.35)),
        ("Broad Log-normal (mu=4.0, sig=0.70)", lambda dt_v: biological_kernel(dt_v, 4.0, 0.70)),
        ("Log-normal (mu=6.0 Gyr, sig=0.35)", lambda dt_v: biological_kernel(dt_v, 6.0, 0.35)),
        ("Hard-step n=1 (Kipping/Spiegel-Turner)", lambda dt_v: biological_kernel_powerlaw(dt_v, 1, 10.0)),
        ("Hard-step n=3 (Carter/Watson)", lambda dt_v: biological_kernel_powerlaw(dt_v, 3, 10.0)),
        ("Hard-step n=5 (Late-arrival limit)", lambda dt_v: biological_kernel_powerlaw(dt_v, 5, 10.0)),
    ]
    rows = []
    for label, kern in specs:
        k_vec = np.array([kern(float(dv)) for dv in (t_grid - t_grid[0])])
        rate = np.zeros_like(t_grid)
        for i in range(1, len(t_grid)):
            p_surv = np.exp(-(cum_haz[i] - cum_haz[:i]))
            rate[i] = float(np.sum(sfh[:i] * f_rocky[:i] * p_surv * k_vec[i - np.arange(i)] * dt))
        rate_norm = rate / float(np.max(rate)) if np.max(rate) > 0 else rate
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[:-1] + rate[1:]) * dt)])
        cum_norm = cum / float(cum[-1]) if cum[-1] > 0 else cum
        rows.append({
            "label": label,
            "t10_rate": float(t_grid[np.where(rate_norm >= 0.10)[0][0]]),
            "t_peak_rate": float(t_grid[int(np.argmax(rate_norm))]),
            "cum_today": float(cum_norm[idx_now]),
            "rate_today": float(rate_norm[idx_now]),
        })
    return rows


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
    through the Galactic disk. For emitters distributed uniformly across disk volume V_gal,
    N_det = rate_per_yr * lifetime_yr * (V_slab(r_det_ly) / V_gal).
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


def grimaldi_exponential_disk_coverage(
    rate_per_yr: float,
    mean_eff_lifetime_yr: float,
    r_det_ly: float,
    r_sun_kpc: float = 8.2,
    r_scale_kpc: float = 2.6,
    r_gal_kpc: float = 16.0,
    disk_thickness_ly: float = 1000.0,
) -> dict:
    """Exponential thin-disk Sigma(R) ~ exp(-R/R_d) shell intersection centered on Solar Circle.

    Replaces uniform-disk geometry with direct 2D polar integration of an exponential stellar
    disk (Bland-Hawthorn & Gerhard 2016) intersected by a vertical slab of thickness H.
    """
    r_det_kpc = r_det_ly / 3261.56
    h_kpc = disk_thickness_ly / 3261.56
    r_grid = np.linspace(0.05, r_gal_kpc, 220)
    dr = float(r_grid[1] - r_grid[0])
    th_grid = np.linspace(0.0, math.pi, 180)
    dth = float(th_grid[1] - th_grid[0])
    R_M, TH_M = np.meshgrid(r_grid, th_grid, indexing="ij")
    sigma_w = R_M * np.exp(-R_M / r_scale_kpc)
    d_proj = np.sqrt(R_M ** 2 + r_sun_kpc ** 2 - 2.0 * R_M * r_sun_kpc * np.cos(TH_M))
    inside_proj = d_proj < r_det_kpc
    z_chord = np.where(inside_proj, 2.0 * np.sqrt(np.maximum(r_det_kpc ** 2 - d_proj ** 2, 0.0)), 0.0)
    vert_frac = np.minimum(1.0, z_chord / h_kpc)
    geom_frac = float(np.sum(sigma_w * vert_frac * dr * dth) / np.sum(sigma_w * dr * dth))
    n_detectable = rate_per_yr * mean_eff_lifetime_yr * geom_frac
    return {
        "r_det_ly": r_det_ly,
        "geom_frac_exp": geom_frac,
        "n_detectable_exp": n_detectable,
        "p_at_least_one_exp": 1.0 - math.exp(-n_detectable),
    }


def lifetime_tail_escape_bound(
    rate_per_yr: float = 1.0e-4,
    l_trap_yr: float = 500.0,
    l_post_yr: float = 1.0e7,
    max_active_mw_95: float = 3.00,
) -> dict:
    """Upper bound on p_esc * eta_leak given Poisson mean E[L_eff] constraint N_dot * E[L_eff] <= C_95."""
    mean_l_max = max_active_mw_95 / rate_per_yr
    p_eta_max = max(0.0, (mean_l_max - l_trap_yr) / (l_post_yr - l_trap_yr))
    return {
        "rate_per_yr": rate_per_yr,
        "l_trap_yr": l_trap_yr,
        "l_post_yr": l_post_yr,
        "mean_l_max_yr": mean_l_max,
        "max_p_esc_times_eta_leak": p_eta_max,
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
    if z_source in ("apogee_gaia", "gcs", "gcs_mh_salaris"):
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
    """Truncated log-normal biological maturation kernel (onset floor 1.0 Gyr, unit mass)."""
    if dt_gyr <= 1.0:
        return 0.0
    z_floor = (math.log(1.0) - math.log(mu_bio)) / sigma_bio
    tail_mass = 0.5 * math.erfc(z_floor / math.sqrt(2.0))
    raw = (1.0 / (dt_gyr * sigma_bio * math.sqrt(2.0 * math.pi))) * math.exp(
        -((math.log(dt_gyr) - math.log(mu_bio)) ** 2) / (2.0 * sigma_bio ** 2)
    )
    return raw / max(tail_mass, 1e-12)


def compute_emergence_curve(
    t_grid: np.ndarray,
    z_source: str = "apogee_gaia",
    mu_bio: float = 4.0,
    sigma_bio: float = 0.35,
    sfh_mode: str = "madau_dickinson",
    lgrb_survival_5gyr: float | None = 0.50,
    jensen_scatter_corr: bool = False,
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
    z16 = z_track["z16"]
    z84 = z_track["z84"]
    f_rocky = z_track["f_rocky"]

    # Couple hazard consistently to the chosen SFH mode and optionally apply exact
    # log-normal Jensen scatter correction <Z^-1.5> = Z50^-1.5 * exp(1.125 * sigma_lnZ^2).
    idx_now_ref = int(np.argmin(np.abs(t_grid - T_TODAY_GYR)))
    sfh_norm = sfh / max(float(sfh[idx_now_ref]), 1e-12)
    if jensen_scatter_corr and len(z_track["bins"]) > 0:
        sigma_ln = np.log(np.maximum(z84, 1e-4) / np.maximum(z16, 1e-4)) / 2.0
        jensen_fac = np.exp(1.125 * np.minimum(sigma_ln, 1.0) ** 2)
    else:
        jensen_fac = np.ones_like(z50)
    raw_haz = np.array(
        [float(sn) * ((0.35 / max(float(zv), 0.05)) ** 1.5) * float(jf) for sn, zv, jf in zip(sfh_norm, z50, jensen_fac)]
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


def leo_delta_v_m_s(mass_earth: float, rad_earth: float, gravity_loss_mode: str = "sqrt_g") -> float:
    """Required chemical LEO delta-v [m/s] (circular orbital + 1.5 km/s gravity/drag loss)."""
    v_esc = 11186.0 * math.sqrt(mass_earth / rad_earth)
    v_orb = v_esc / math.sqrt(2.0)
    if gravity_loss_mode == "sqrt_g":
        return v_orb + 1500.0 * math.sqrt(mass_earth / (rad_earth ** 2))
    if gravity_loss_mode == "constant_tw":
        return v_orb + 1500.0 * math.sqrt(mass_earth / rad_earth)
    raise ValueError(f"Unknown gravity_loss_mode: {gravity_loss_mode}")


def otegi_mass_earth(rad_earth: float, pure_rocky: bool = False) -> float:
    """Otegi et al. (2020) A&A 634, A43 rocky (R<=1.6) vs volatile M(R) scaling [M_Earth]."""
    if pure_rocky or rad_earth <= 1.6:
        return 0.90 * (rad_earth ** 3.45)
    return 1.74 * (rad_earth ** 1.58)


def ssto_mass_limit_for_radius(
    rad_earth: float,
    eps: float = STAGE_INERT_FRAC,
    ve: float = VE_HYDROLOX_M_S,
) -> float:
    """Exact upper planetary mass [M_Earth] permitting single-stage hydrolox orbit at radius R."""
    dv_crit = ve * math.log(1.0 / eps)
    lo, hi = 0.01, 15.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if leo_delta_v_m_s(mid, rad_earth) <= dv_crit:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def multistage_payload_fraction(delta_v_m_s: float, n_stages: int, eps: float = STAGE_INERT_FRAC, ve: float = VE_HYDROLOX_M_S) -> float:
    """Exact Tsiolkovsky payload fraction m_pay / m_0 for N equal stages with inert fraction eps."""
    r_stage = math.exp((delta_v_m_s / n_stages) / ve)
    if eps * r_stage >= 1.0:
        return 0.0
    per_stage = (1.0 - eps * r_stage) / (r_stage * (1.0 - eps))
    return float(per_stage ** n_stages)


def infinite_stage_payload_fraction(delta_v_m_s: float, eps: float = STAGE_INERT_FRAC, ve: float = VE_HYDROLOX_M_S) -> float:
    """Exact N -> infinity Tsiolkovsky upper bound: exp(-delta_v / ((1 - eps) * ve))."""
    return float(math.exp(-delta_v_m_s / ((1.0 - eps) * ve)))


def earth_baseline() -> dict:
    """Exact LEO chemical launch metrics for Earth (1.0 M_E, 1.0 R_E, 15% gravity+drag)."""
    v_esc = 11186.0
    v_orb = v_esc / math.sqrt(2.0)
    dv_leo = leo_delta_v_m_s(1.0, 1.0)
    p1 = multistage_payload_fraction(dv_leo, 1)
    p3 = multistage_payload_fraction(dv_leo, 3)
    return {
        "name": "Earth",
        "type": "Rocky terrestrial",
        "mass": 1.00,
        "radius": 1.00,
        "g_rel": 1.00,
        "v_esc": v_esc,
        "v_orb": v_orb,
        "dv_leo": dv_leo,
        "ssto_leo_pay_frac": p1,
        "three_stage_leo_pay_frac": p3,
        "glow_to_payload_3stg": 1.0 / p3,
    }


def two_sided_planetary_window(
    m_floor_earth: float = 0.50,
    r_floor_earth: float = 0.80,
    pay3_floor: float = 0.03,
) -> dict:
    """Two-sided planetary Goldilocks window contrasting RV-biased NASA ps vs Hsu+2019 FGK completeness.

    Enforces BOTH a lower atmospheric/tectonic/dynamo retention floor
    (M >= m_floor_earth, R >= r_floor_earth; Zahnle & Catling 2017) AND upper
    chemical launch / compositional walls (SSTO feasible or 3-stg >= pay3_floor
    within R <= 1.6 R_Earth rocky regime).
    """
    nasa = load_nasa_exoplanets()
    hsu = load_hsu2019_fgk()
    hsu_64_s = hsu["regimes"]["fgk_0p5_64d_small_0p75_2p5"]
    hsu_64_r = hsu["regimes"]["fgk_0p5_64d_rocky_0p75_1p5"]
    small = nasa["small_planets"]
    n_tot = len(small)
    above_floor = [p for p in small if p["mass_earth"] >= m_floor_earth and p["rad_earth"] >= r_floor_earth]
    rocky_above_floor = [p for p in above_floor if p["rad_earth"] <= 1.6]
    ssto_goldilocks = [p for p in rocky_above_floor if p["ssto_frac"] > 0.0]
    pay3_goldilocks = [p for p in rocky_above_floor if p["pay3_frac"] >= pay3_floor]
    earth_like_goldilocks = [
        p for p in rocky_above_floor if p["pay3_frac"] >= earth_baseline()["three_stage_leo_pay_frac"]
    ]
    return {
        "n_small": n_tot,
        "m_floor_earth": m_floor_earth,
        "r_floor_earth": r_floor_earth,
        "n_above_floor": len(above_floor),
        "n_below_floor": n_tot - len(above_floor),
        "n_rocky_above_floor": len(rocky_above_floor),
        "n_ssto_goldilocks": len(ssto_goldilocks),
        "frac_ssto_goldilocks": len(ssto_goldilocks) / float(n_tot),
        "n_pay3_3pct_goldilocks": len(pay3_goldilocks),
        "frac_pay3_3pct_goldilocks": len(pay3_goldilocks) / float(n_tot),
        "n_earth_pay3_goldilocks": len(earth_like_goldilocks),
        "frac_earth_pay3_goldilocks": len(earth_like_goldilocks) / float(n_tot),
        "hsu_64d_small_two_sided_goldilocks": hsu_64_s["frac_two_sided_rocky_ssto_goldilocks"],
        "hsu_64d_rocky_two_sided_goldilocks": hsu_64_r["frac_two_sided_rocky_ssto_goldilocks"],
    }


def chabrier_imf_grid(m_min: float = 0.08, m_max: float = 100.0, n_pts: int = 600) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chabrier (2003) PASP 115, 763 Galactic-disk single-star IMF and MS lifetimes.

    Uses base-10 logarithm per Chabrier Eq. (17): log-normal peak at m_c = 0.079 M_sun
    with sigma = 0.69 in log10(M) for M <= 1.0 M_sun, joined continuously to x = 1.3
    (M^-1.3 in dN/dlnM) above 1.0 M_sun across the full H-burning stellar mass range [0.08, 100] M_sun.
    Returns (masses_sun, dN_dlnM_norm, tau_ms_gyr) with d(ln M) integration weights.
    """
    lnm = np.linspace(math.log(m_min), math.log(m_max), n_pts)
    m = np.exp(lnm)
    log10m = np.log10(m)
    log10_mc = math.log10(0.079)
    a_log = math.exp(-((0.0 - log10_mc) ** 2) / (2.0 * (0.69 ** 2)))
    xi = np.where(
        m <= 1.0,
        np.exp(-((log10m - log10_mc) ** 2) / (2.0 * (0.69 ** 2))),
        a_log * (m ** -1.3),
    )
    xi = xi / float(np.trapezoid(xi, lnm))
    tau_ms = 10.0 * (m ** -2.5)
    return m, xi, tau_ms


def imf_weighted_emergence_curve(
    t_grid: np.ndarray,
    z_source: str = "apogee_gaia",
    sfh_mode: str = "madau_dickinson",
    f_mdwarf_surv: float = 0.0,
    lgrb_survival_5gyr: float | None = 0.50,
    mu_bio: float = 4.0,
    sigma_bio: float = 0.35,
    loeb_persistent: bool = False,
    m_mdwarf_cut: float = 0.50,
    hz_life_scale: float = 1.0,
) -> dict:
    """Convolve star formation with Chabrier (2003) IMF stellar lifetimes hz_life_scale * 10 M^-2.5 Gyr.

    - Stars with M < m_mdwarf_cut (default 0.50 M_sun) are weighted by f_mdwarf_surv.
    - hz_life_scale = 1.0 uses total MS lifetime tau_MS; 0.60 enforces solar moist-greenhouse
      HZ duration tau_HZ ~ 6 Gyr * M^-2.5.
    """
    dt = float(t_grid[1] - t_grid[0])
    opz = np.array([t_to_one_plus_z(float(tv)) for tv in t_grid])
    sfh = np.array(
        [psi_madau_dickinson(float(x)) for x in opz]
        if sfh_mode == "madau_dickinson"
        else [sfh_milky_way_disk(float(tv)) for tv in t_grid]
    )
    z_track = evaluate_metallicity_track(t_grid, z_source=z_source)
    z50, f_rocky = z_track["z50"], z_track["f_rocky"]
    idx_now = int(np.argmin(np.abs(t_grid - T_TODAY_GYR)))
    idx_noon = int(np.argmin(np.abs(t_grid - 3.5)))
    sfh_norm = sfh / max(float(sfh[idx_now]), 1e-12)
    raw_haz = np.array([float(sn) * ((0.35 / max(float(zv), 0.05)) ** 1.5) for sn, zv in zip(sfh_norm, z50)])
    if lgrb_survival_5gyr is None:
        lam = 0.0
    else:
        mask_5 = (t_grid >= 8.8) & (t_grid <= T_TODAY_GYR)
        lam = -math.log(lgrb_survival_5gyr) / float(np.trapezoid(raw_haz[mask_5], t_grid[mask_5]))
    haz = lam * raw_haz
    cum_haz = np.concatenate([[0.0], np.cumsum(0.5 * (haz[:-1] + haz[1:]) * dt)])
    noon_ratio = float(haz[idx_noon] / haz[idx_now]) if haz[idx_now] > 0 else 0.0

    m_grid, xi_imf, tau_ms = chabrier_imf_grid()
    tau_hab_star = hz_life_scale * tau_ms
    lnm = np.log(m_grid)
    w_star = np.where(m_grid < m_mdwarf_cut, f_mdwarf_surv, 1.0) * xi_imf

    dt_vals = t_grid - t_grid[0]
    kern_imf = np.zeros_like(dt_vals)
    for k, dv in enumerate(dt_vals):
        if dv <= 1.0:
            continue
        alive = tau_hab_star >= dv
        frac_alive = float(np.trapezoid(w_star * alive, lnm))
        if loeb_persistent:
            kern_imf[k] = frac_alive
        else:
            kern_imf[k] = biological_kernel(float(dv), mu_bio, sigma_bio) * frac_alive

    rate_raw = np.zeros_like(t_grid)
    for i in range(1, len(t_grid)):
        p_surv = np.exp(-(cum_haz[i] - cum_haz[:i]))
        rate_raw[i] = float(np.sum(sfh[:i] * f_rocky[:i] * p_surv * kern_imf[i - np.arange(i)] * dt))

    cum_raw = np.concatenate([[0.0], np.cumsum(0.5 * (rate_raw[:-1] + rate_raw[1:]) * dt)])
    cum_norm = cum_raw / float(cum_raw[-1]) if cum_raw[-1] > 0 else cum_raw
    max_r = float(np.max(rate_raw))
    rate_norm = rate_raw / max_r if max_r > 0 else rate_raw
    return {
        "f_mdwarf_surv": f_mdwarf_surv,
        "loeb_persistent": loeb_persistent,
        "noon_hazard_ratio": noon_ratio,
        "rate_raw": rate_raw,
        "rate_norm": rate_norm,
        "cum_norm": cum_norm,
        "cum_today": float(cum_norm[idx_now]),
        "rate_today_raw": float(rate_raw[idx_now]),
        "t10_rate": float(t_grid[np.where(rate_norm >= 0.10)[0][0]]) if max_r > 0 else 0.0,
        "t50_rate": float(t_grid[np.where(rate_norm >= 0.50)[0][0]]) if max_r > 0 else 0.0,
        "t_peak_rate": float(t_grid[int(np.argmax(rate_norm))]),
    }


def imf_horizon_sensitivity() -> dict:
    """Audit T_max truncation (25/60/300 Gyr), continuous HZ scale (0.60x vs 1.0x), and M_cut (0.45-0.65)."""
    horizons = []
    for tmax, npts in ((25.0, 500), (60.0, 1200), (300.0, 1500)):
        tg = np.linspace(0.1, tmax, npts)
        gk = imf_weighted_emergence_curve(tg, f_mdwarf_surv=0.0, loeb_persistent=False)
        gk_hz = imf_weighted_emergence_curve(tg, f_mdwarf_surv=0.0, loeb_persistent=False, hz_life_scale=0.60)
        loeb = imf_weighted_emergence_curve(tg, f_mdwarf_surv=1.0, loeb_persistent=True)
        horizons.append({
            "t_max_gyr": tmax,
            "gk_cum_today": gk["cum_today"],
            "gk_hz60_cum_today": gk_hz["cum_today"],
            "loeb_cum_today": loeb["cum_today"],
            "loeb_t_peak": loeb["t_peak_rate"],
        })
    t60 = np.linspace(0.1, 60.0, 1200)
    m_cuts = []
    for mc in (0.45, 0.50, 0.65):
        r = imf_weighted_emergence_curve(t60, f_mdwarf_surv=0.0, loeb_persistent=True, m_mdwarf_cut=mc)
        m_cuts.append({"m_cut_msun": mc, "t_peak_60": r["t_peak_rate"], "cum_today_60": r["cum_today"]})
    return {"horizons": horizons, "m_cut_sweep": m_cuts}


def hypothesis_joint_posterior(n_samples: int = 25000, seed: int = 42) -> dict:
    """Coupled Drake-Grimaldi hypothesis Monte Carlo across Sections 2-5 priors.

    Combines empirical stellar/LGRB/exoplanet ranges:
      - SFR_Msun ~ U[0.7, 2.0] M_sun/yr (Robitaille & Whitney 2010; Licquia & Newman 2015)
        converted to planetary host systems/yr via exact Chabrier (2003) [0.08, 100] M_sun
        mean stellar mass (<M_*> = 0.6045 M_sun), Raghavan+2010 multiplicity n_mult ~ U[1.47, 1.65]
        stars/system (<M_sys> ~ 0.94 M_sun), and close-binary survival U[0.792, 0.905]
      - LGRB 5-Gyr survival U[0.45, 0.90], Salaris metal survival U[0.75, 0.95],
      - G/K fraction of full Chabrier IMF U[0.12, 0.22] (exact 0.5-1.25 M_sun = 0.165),
      - Hsu+2019 HZ rocky+small & SSTO-launchable fractions
    with agnostic log-uniform priors on unmeasured biological/O2-land/lifetime/beaming factors:
      - f_bio ~ LogU[1e-3, 1.0], f_O2_land ~ LogU[1e-2, 1.0], E[L_eff] ~ LogU[1e2, 1e6] yr, f_det ~ LogU[1e-2, 1.0]
    and contrasts three targeted prior regimes (Copernican optimistic vs Rare-Bio vs Short-L/Quiet)
    under the idealized full-disk 95% CW bound N_det = N_dot_B * E[L_eff] * f_det <= 3.00.
    """
    m_full, xi_full, _ = chabrier_imf_grid(0.08, 100.0, 800)
    mean_m_full = float(np.trapezoid(m_full * xi_full, np.log(m_full)))

    def _run_prior_mc(
        bio_log_bounds: tuple[float, float],
        o2_log_bounds: tuple[float, float],
        l_log_bounds: tuple[float, float],
        seed_offset: int,
    ) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng_loc = np.random.default_rng(seed + seed_offset)
        sfr_msun_yr = rng_loc.uniform(0.7, 2.0, n_samples)
        n_mult_sys = rng_loc.uniform(1.47, 1.65, n_samples)
        f_bin_sys = rng_loc.uniform(0.792, 0.905, n_samples)
        n_dot_star = (sfr_msun_yr / (mean_m_full * n_mult_sys)) * f_bin_sys
        f_gk_imf = rng_loc.uniform(0.12, 0.22, n_samples)
        f_lgrb_surv = rng_loc.uniform(0.45, 0.90, n_samples)
        f_z_rocky = rng_loc.uniform(0.75, 0.95, n_samples)
        eta_hz_rocky = rng_loc.uniform(0.10, 0.55, n_samples)
        f_ssto_launch = rng_loc.uniform(0.25, 0.75, n_samples)

        f_bio = 10.0 ** rng_loc.uniform(bio_log_bounds[0], bio_log_bounds[1], n_samples)
        f_o2_land = 10.0 ** rng_loc.uniform(o2_log_bounds[0], o2_log_bounds[1], n_samples)
        l_eff_yr = 10.0 ** rng_loc.uniform(l_log_bounds[0], l_log_bounds[1], n_samples)
        f_detect = 10.0 ** rng_loc.uniform(-2.0, 0.0, n_samples)

        n_dot_raw_sys = sfr_msun_yr / (mean_m_full * n_mult_sys)
        n_dot_star = n_dot_raw_sys * f_bin_sys
        n_dot_gk = n_dot_star * f_gk_imf
        n_dot_lgrb = n_dot_gk * f_lgrb_surv
        n_dot_z = n_dot_lgrb * f_z_rocky
        n_dot_hz_rocky = n_dot_z * eta_hz_rocky
        n_dot_bio = n_dot_hz_rocky * f_bio
        n_dot_pre_metal = n_dot_bio * (1.0 - f_o2_land)
        n_dot_b = n_dot_bio * f_o2_land
        n_dot_a = n_dot_b * f_ssto_launch
        n_dot_surf = n_dot_b - n_dot_a
        n_active_intrinsic = n_dot_b * l_eff_yr
        n_det = n_active_intrinsic * f_detect
        surv = n_det <= 3.00
        frac_violate = float(np.mean(~surv))
        summary = {
            "prior_violating_c95_frac": frac_violate,
            "prior_surviving_c95_frac": 1.0 - frac_violate,
            "uncond_n_det_median": float(np.median(n_det)),
            "cond_n_dot_b_median": float(np.median(n_dot_b[surv])),
            "cond_n_active_intrinsic_median": float(np.median(n_active_intrinsic[surv])),
        }
        stages = {
            "n_dot_raw_sys": n_dot_raw_sys,
            "n_dot_star": n_dot_star,
            "n_dot_gk": n_dot_gk,
            "n_dot_lgrb": n_dot_lgrb,
            "n_dot_z": n_dot_z,
            "n_dot_hz_rocky": n_dot_hz_rocky,
            "n_dot_bio": n_dot_bio,
            "n_dot_pre_metal": n_dot_pre_metal,
            "n_dot_surf": n_dot_surf,
            "n_dot_b": n_dot_b,
            "n_dot_a": n_dot_a,
            "n_active_intrinsic": n_active_intrinsic,
            "n_det": n_det,
            "f_bio": f_bio,
            "f_o2_land": f_o2_land,
            "l_eff_yr": l_eff_yr,
            "f_detect": f_detect,
            "f_ssto_launch": f_ssto_launch,
            "surv": surv,
        }
        return summary, stages

    base_sum, st = _run_prior_mc((-3.0, 0.0), (-2.0, 0.0), (2.0, 6.0), 0)
    surv = st["surv"]

    def _pct(arr: np.ndarray) -> list[float]:
        return [float(np.percentile(arr, 16)), float(np.median(arr)), float(np.percentile(arr, 84))]

    prior_sensitivity = {
        "copernican_optimistic": _run_prior_mc((-1.0, 0.0), (-1.0, 0.0), (4.0, 7.0), 1)[0],
        "rare_bio_only": _run_prior_mc((-4.0, -2.0), (-1.0, 0.0), (4.0, 7.0), 2)[0],
        "short_l_quiet_only": _run_prior_mc((-1.0, 0.0), (-1.0, 0.0), (2.0, 4.0), 3)[0],
    }

    return {
        "n_samples": n_samples,
        "mean_m_chabrier_full": mean_m_full,
        "n_dot_star_sys_p16_50_84": _pct(st["n_dot_star"]),
        "prior_violating_c95_frac": base_sum["prior_violating_c95_frac"],
        "prior_surviving_c95_frac": base_sum["prior_surviving_c95_frac"],
        "unconditioned": {
            "n_dot_b_p16_50_84": _pct(st["n_dot_b"]),
            "n_dot_a_p16_50_84": _pct(st["n_dot_a"]),
            "n_active_intrinsic_p16_50_84": _pct(st["n_active_intrinsic"]),
            "n_det_p16_50_84": _pct(st["n_det"]),
        },
        "conditioned_null_c95": {
            "n_dot_raw_sys_p16_50_84": _pct(st["n_dot_raw_sys"][surv]),
            "n_dot_star_p16_50_84": _pct(st["n_dot_star"][surv]),
            "n_dot_gk_p16_50_84": _pct(st["n_dot_gk"][surv]),
            "n_dot_lgrb_p16_50_84": _pct(st["n_dot_lgrb"][surv]),
            "n_dot_z_p16_50_84": _pct(st["n_dot_z"][surv]),
            "n_dot_hz_rocky_p16_50_84": _pct(st["n_dot_hz_rocky"][surv]),
            "n_dot_bio_p16_50_84": _pct(st["n_dot_bio"][surv]),
            "n_dot_pre_metal_p16_50_84": _pct(st["n_dot_pre_metal"][surv]),
            "n_dot_surf_p16_50_84": _pct(st["n_dot_surf"][surv]),
            "n_dot_b_p16_50_84": _pct(st["n_dot_b"][surv]),
            "n_dot_a_p16_50_84": _pct(st["n_dot_a"][surv]),
            "n_active_intrinsic_p16_50_84": _pct(st["n_active_intrinsic"][surv]),
            "n_det_p16_50_84": _pct(st["n_det"][surv]),
            "f_bio_med_p16_p84": _pct(st["f_bio"][surv]),
            "f_o2_land_med_p16_p84": _pct(st["f_o2_land"][surv]),
            "f_ssto_launch_med_p16_p84": _pct(st["f_ssto_launch"][surv]),
            "l_eff_yr_p16_50_84": _pct(st["l_eff_yr"][surv]),
            "f_detect_p16_50_84": _pct(st["f_detect"][surv]),
        },
        "prior_sensitivity": prior_sensitivity,
    }


def physical_extension_bounds(joint: dict | None = None) -> dict:
    """Quantify extended physical bounds beyond the baseline empirical catalogs.

    Covers: (1) crustal industrial ore/fossil cycle budget inside stellar HZ windows;
    (2) exomoon empirical absence in Kepler/NASA transit catalogs + nested gravity well;
    (3) 0.9c relativistic kinetic energy and ISM proton impact vs 0.01c intra-disk transit;
    (4) Milky-Way-to-observable-universe scaling consistent with C_95=3.00 and G-HAT.
    """
    jp = joint if joint is not None else hypothesis_joint_posterior()
    tau_ms_g = 10.0
    tau_hz_g = 0.60 * tau_ms_g
    tau_ms_k07 = 10.0 * (0.7 ** -2.5)
    tau_hz_k07 = 0.60 * tau_ms_k07
    o2_lag_earth = 4.0

    beta_fast = 0.90
    gamma_fast = 1.0 / math.sqrt(1.0 - beta_fast * beta_fast)
    ke_ratio_fast = gamma_fast - 1.0
    proton_rest_gev = 0.938272
    ism_proton_gev = ke_ratio_fast * proton_rest_gev
    disk_diam_ly = 1.0e5
    m31_dist_ly = 2.5e6
    beta_slow = 0.01

    n_act_16, n_active_cond_med, n_act_84 = jp["conditioned_null_c95"]["n_active_intrinsic_p16_50_84"]
    n_det_cond_med = jp["conditioned_null_c95"]["n_det_p16_50_84"][1]

    # Exact flat-LambdaCDM Chabrier (0.63 * psi_MD14, return R=0.41) stellar-mass scaling
    # separating unobservable t_0=13.8 Gyr particle horizon vs causal past light cone (z<=8).
    t_cos_grid = np.linspace(0.1, 25.0, 500)
    ap_md_cos = compute_emergence_curve(t_cos_grid, z_source="apogee_gaia", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.50)
    c_over_h0_mpc = 299792.458 / 67.4
    zs = np.linspace(0.0, 8.0, 801)
    dz = float(zs[1] - zs[0])
    ez = np.sqrt(OMEGA_M * ((1.0 + zs) ** 3) + OMEGA_L)
    chi = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / ez[:-1] + 1.0 / ez[1:]) * dz)]) * c_over_h0_mpc

    def _t_of_z(zv: float) -> float:
        a = 1.0 / (1.0 + zv)
        return math.asinh(math.sqrt(OMEGA_L / OMEGA_M) * (a ** 1.5)) / (1.5 * H0_GYR_INV * math.sqrt(OMEGA_L))

    t_z = np.array([_t_of_z(float(zv)) for zv in zs])
    psi_z = np.array([psi_madau_dickinson(1.0 + float(zv)) for zv in zs])
    dt_gyr = np.abs(np.diff(t_z))
    psi_mid = 0.5 * (psi_z[:-1] + psi_z[1:])
    m_step = 0.63 * psi_mid * dt_gyr * 1.0e9 * (1.0 - 0.41)
    rho_at_z = np.zeros_like(zs)
    rho_at_z[:-1] = np.cumsum(m_step[::-1])[::-1]

    dvc_dz = 4.0 * math.pi * (chi ** 2) * (c_over_h0_mpc / ez)
    em_ratio = np.array([float(np.interp(tz, t_cos_grid, ap_md_cos["rate_norm"])) / ap_md_cos["rate_today"] for tz in t_z])

    z_hi = np.geomspace(8.0, 1089.0, 400)
    chi_ph = float(chi[-1]) + float(np.trapezoid(1.0 / np.sqrt(OMEGA_M * ((1.0 + z_hi) ** 3) + OMEGA_L), z_hi)) * c_over_h0_mpc
    v_ph = (4.0 / 3.0) * math.pi * (chi_ph ** 3)
    mw_mstar = 6.08e10  # Licquia & Newman (2015) Milky Way stellar mass
    rho0_chabrier = float(rho_at_z[0])
    n_mw_particle_horizon = v_ph * (rho0_chabrier / mw_mstar)
    n_mw_lightcone_raw = float(np.trapezoid(dvc_dz * (rho_at_z / mw_mstar), zs))
    n_mw_lightcone_cs = float(np.trapezoid(dvc_dz * (rho_at_z / mw_mstar) * em_ratio, zs))

    return {
        "resource_cycle_window": {
            "g10_tau_hz_gyr": tau_hz_g,
            "g10_post_o2_window_gyr": max(0.0, tau_hz_g - o2_lag_earth),
            "k07_tau_ms_gyr": tau_ms_k07,
            "k07_tau_hz_gyr": tau_hz_k07,
            "k07_post_o2_window_gyr": max(0.0, tau_hz_k07 - o2_lag_earth),
        },
        "exomoons": {
            "confirmed_temperate_rocky_in_nasa_ps": 0,
            "zahnle_catling_min_mass_earth": 0.50,
            "zahnle_catling_min_radius_earth": 0.80,
        },
        "relativistic_and_intergalactic": {
            "beta_fast": beta_fast,
            "gamma_fast": gamma_fast,
            "specific_ke_over_c2": ke_ratio_fast,
            "ism_proton_ke_gev": ism_proton_gev,
            "mw_disk_cross_fast_kyr": (disk_diam_ly / beta_fast) / 1.0e3,
            "mw_disk_cross_slow_0p01c_myr": (disk_diam_ly / beta_slow) / 1.0e6,
            "intergalactic_2p5mly_fast_myr": (m31_dist_ly / beta_fast) / 1.0e6,
            "intergalactic_2p5mly_slow_0p01c_myr": (m31_dist_ly / beta_slow) / 1.0e6,
        },
        "cosmic_scaling": {
            "mw_cond_n_active_intrinsic_p16_50_84": [n_act_16, n_active_cond_med, n_act_84],
            "mw_cond_n_active_intrinsic_median": n_active_cond_med,
            "mw_cond_n_det_median": n_det_cond_med,
            "mw_c95_limit": 3.00,
            "rho_star_chabrier_z0_msun_mpc3": rho0_chabrier,
            "particle_horizon_gpc": chi_ph / 1.0e3,
            "n_mw_equiv_particle_horizon_t0": n_mw_particle_horizon,
            "n_mw_equiv_lightcone_raw_z8": n_mw_lightcone_raw,
            "n_mw_equiv_lightcone_cosmic_spring": n_mw_lightcone_cs,
            "universe_lightcone_active_med_p16_p84": [
                n_mw_lightcone_cs * n_active_cond_med,
                n_mw_lightcone_cs * n_act_16,
                n_mw_lightcone_cs * n_act_84,
            ],
            "universe_spacelike_t0_active_med_p16_p84": [
                n_mw_particle_horizon * n_active_cond_med,
                n_mw_particle_horizon * n_act_16,
                n_mw_particle_horizon * n_act_84,
            ],
        },
    }


def _eval_competing_risk_regime(
    key: str,
    label: str,
    p_nuc_100: float,
    p_ai_bio_100: float,
    tau_res_yr: float,
    t_esc_yr: float,
    n_dot_b: float,
    n_dot_a: float,
    lam_nat_yr: float = 0.0,
    lam_flare_yr: float = 0.0,
    lam_kess_yr: float = 0.0,
    flare_rebuild_yr: float = 75.0,
    flare_stall_frac: float = 0.0,
    k_stages: int = 4,
    t_spring_yr: float = 5.0e9,
    l_plat_yr: float = 1.0e6,
    c95: float = 3.00,
) -> dict:
    """Solve Erlang-k sequential escape racing nuclear/AI, natural reset, flares, Kessler & plateau.

    - Only Branch A launchable worlds experience Kessler LEO lockout (lam_kess_yr); SSTO-blocked
      Branch B worlds (n_dot_surf) cannot deploy dense LEO shells, so they race solely between
      extinction/natural reset and fossil/resource plateau.
    - Superflares delay orbital builds via rebuild lag (stretching effective T_esc by factor
      1 + lam_flare * flare_rebuild_yr); baseline sets permanent flare_stall_frac = 0.0 because
      Okamoto+2021 constrains flare frequency, not permanent societal stall.
    """
    lam_nuc = -math.log(max(1.0 - p_nuc_100, 1.0e-12)) / 100.0
    lam_ai = -math.log(max(1.0 - p_ai_bio_100, 1.0e-12)) / 100.0
    lam_anth = lam_nuc + lam_ai
    lam_ext = lam_anth + lam_nat_yr
    lam_res = 1.0 / tau_res_yr
    lam_flare_stall = lam_flare_yr * flare_stall_frac
    # Branch A effective climb rate slowed by superflare grid/LEO rebuilds
    t_esc_eff_yr = t_esc_yr * (1.0 + lam_flare_yr * flare_rebuild_yr)
    lam_plat_a = lam_res + lam_flare_stall + lam_kess_yr
    lam_stop_a = lam_ext + lam_plat_a
    stage_rate = float(k_stages) / t_esc_eff_yr

    p_esc_a = (stage_rate / (lam_stop_a + stage_rate)) ** k_stages
    p_stop_a = 1.0 - p_esc_a
    p_ext_anth_a = (lam_anth / lam_stop_a) * p_stop_a
    p_ext_nat_only_a = (lam_nat_yr / lam_stop_a) * p_stop_a
    p_ext_a = p_ext_anth_a + p_ext_nat_only_a
    p_plat_a = (lam_plat_a / lam_stop_a) * p_stop_a
    tau_prec_a_yr = p_stop_a / lam_stop_a  # exact E[min(T_esc, T_stop)] identity

    # Surface-locked Branch B worlds (SSTO-impossible): lam_kess_yr = 0 identically
    n_dot_surf = max(0.0, n_dot_b - n_dot_a)
    lam_plat_surf = lam_res + lam_flare_stall
    lam_stop_surf = lam_ext + lam_plat_surf
    p_plat_surf = lam_plat_surf / lam_stop_surf
    p_ext_anth_surf = lam_anth / lam_stop_surf
    p_ext_nat_only_surf = lam_nat_yr / lam_stop_surf
    p_ext_surf = p_ext_anth_surf + p_ext_nat_only_surf

    rate_esc = n_dot_a * p_esc_a
    rate_plat_a = n_dot_a * p_plat_a
    rate_plat_surf = n_dot_surf * p_plat_surf
    rate_plat_total = rate_plat_a + rate_plat_surf
    rate_ext_anth_total = n_dot_a * p_ext_anth_a + n_dot_surf * p_ext_anth_surf
    rate_ext_nat_total = n_dot_a * p_ext_nat_only_a + n_dot_surf * p_ext_nat_only_surf
    n_esc_5gyr = rate_esc * t_spring_yr
    n_plat_5gyr = rate_plat_total * t_spring_yr
    n_conc_quiet_plat = rate_plat_total * l_plat_yr
    max_quiet_post_yr = (c95 / rate_esc) if rate_esc > 0.0 else math.inf

    return {
        "key": key,
        "label": label,
        "p_nuc_100": p_nuc_100,
        "p_ai_bio_100": p_ai_bio_100,
        "p_nat_100": 1.0 - math.exp(-lam_nat_yr * 100.0),
        "lam_nat_yr": lam_nat_yr,
        "lam_anth_yr": lam_anth,
        "lam_flare_yr": lam_flare_yr,
        "lam_kess_yr": lam_kess_yr,
        "lam_ext_per_yr": lam_ext,
        "lam_res_per_yr": lam_plat_a,
        "lam_plat_surf_per_yr": lam_plat_surf,
        "tau_res_yr": tau_res_yr,
        "t_esc_yr": t_esc_yr,
        "t_esc_eff_yr": t_esc_eff_yr,
        "k_stages": k_stages,
        "p_esc_a": p_esc_a,
        "p_plat_a": p_plat_a,
        "p_ext_a": p_ext_a,
        "p_ext_anth_a": p_ext_anth_a,
        "p_ext_nat_only_a": p_ext_nat_only_a,
        "tau_prec_a_yr": tau_prec_a_yr,
        "p_plat_surf": p_plat_surf,
        "p_ext_surf": p_ext_surf,
        "p_ext_anth_surf": p_ext_anth_surf,
        "p_ext_nat_only_surf": p_ext_nat_only_surf,
        "rate_esc_per_yr": rate_esc,
        "rate_plat_a_per_yr": rate_plat_a,
        "rate_plat_surf_per_yr": rate_plat_surf,
        "rate_plat_total_per_yr": rate_plat_total,
        "rate_ext_anth_total_per_yr": rate_ext_anth_total,
        "rate_ext_nat_total_per_yr": rate_ext_nat_total,
        "n_esc_5gyr": n_esc_5gyr,
        "n_plat_5gyr": n_plat_5gyr,
        "n_conc_quiet_plat_1myr": n_conc_quiet_plat,
        "max_post_escape_leakage_yr_at_c95": max_quiet_post_yr,
    }


def competing_risks_surviving_worlds(joint: dict | None = None) -> dict:
    """Non-naive competing-risks survival matrix grounded on N=1 priors & conditioned rates.

    Explicitly separates measured Galactic/exoplanetary throughput (from our C_95-conditioned
    posterior) from subjective N=1 Earth/Ord(2020)/fossil R/P and geophysical/LEO reset benchmarks:
      - VEI-8 supereruptions: 1/100 kyr (Mason+2004) to 1/17 kyr bias-corrected (Rougier+2018)
      - 1-km NEA climate-disruption impact: 1/600 kyr (Chapman & Morrison 1994)
      - Mass extinction (10-km bolide ~1/75 Myr + LIP flood basalts ~1/30 Myr)
      - Solar-type X700/X1000 superflares (Okamoto+2021) + Kessler LEO debris cascade (Kessler 1978)
    """
    jp = joint if joint is not None else hypothesis_joint_posterior()
    n_dot_b_med = jp["conditioned_null_c95"]["n_dot_b_p16_50_84"][1]
    n_dot_a_med = jp["conditioned_null_c95"]["n_dot_a_p16_50_84"][1]
    n_dot_b_p16 = jp["conditioned_null_c95"]["n_dot_b_p16_50_84"][0]
    n_dot_a_p16 = jp["conditioned_null_c95"]["n_dot_a_p16_50_84"][0]

    lam_vei8_mason = 1.0 / 100000.0
    lam_vei8_rougier = 1.0 / 17000.0
    lam_ast_1km = 1.0 / 600000.0
    lam_ast_10km = 1.0 / 75.0e6
    lam_lip_basalt = 1.0 / 30.0e6
    lam_mass_ext = lam_ast_10km + lam_lip_basalt
    lam_nat_low = lam_vei8_mason + lam_ast_1km + lam_mass_ext
    lam_nat_earth = lam_vei8_rougier + lam_ast_1km + lam_mass_ext  # ~6.05e-5 /yr (~0.60%/cty)
    lam_flare_x700 = 1.0 / 3000.0
    lam_kessler_leo = 1.0 / 300.0

    # Nuclear risk anchored strictly to Ord (2020) Table 6.1 (0.1% = 1 in 1,000), vs 5% Elevated race
    # (key, label, p_nuc_100, p_ai_bio_100, tau_res_yr, t_esc_yr, lam_nat_yr, lam_flare_yr, lam_kess_yr)
    specs = [
        ("benign_fast", "Benign Hazards, Fast Escape (control)", 0.0005, 0.010, 1000.0, 150.0, lam_nat_earth, 0.0, 0.0),
        ("ord_baseline", "Ord (2020) + Earth VEI-8/NEA, 250 yr", 0.001, 0.130, 400.0, 250.0, lam_nat_earth, 0.0, 0.0),
        ("ord_tight_fossil", "Ord + Tight Fossil Plateau + Earth Nat", 0.001, 0.130, 200.0, 400.0, lam_nat_earth, 0.0, 0.0),
        ("escalating_race", "Elevated Nuc+AI (5%/25%) + Earth Nat", 0.050, 0.250, 300.0, 400.0, lam_nat_earth, 0.0, 0.0),
        ("quiet_plateau", "Decarbonized/Resource Equilibrium", 0.001, 0.030, 150.0, 600.0, lam_nat_earth, 0.0, 0.0),
        ("heavy_gravity_climb", "Ord + High-Delta-v Slow Climb (800 yr)", 0.001, 0.130, 250.0, 800.0, lam_nat_earth, 0.0, 0.0),
        ("active_debris_volcanic", "Active Debris/Super-Volc (10x Earth Nat)", 0.001, 0.130, 250.0, 500.0, 10.0 * lam_nat_earth, 0.0, 0.0),
        ("kessler_flare_congested", "Ord + Kepler Superflare + Kessler LEO Lock", 0.001, 0.130, 250.0, 500.0, lam_nat_earth, lam_flare_x700, lam_kessler_leo),
    ]

    regimes_med = [
        _eval_competing_risk_regime(k, lbl, pn, pa, tr, te, n_dot_b_med, n_dot_a_med, lam_nat_yr=ln, lam_flare_yr=lf, lam_kess_yr=lk)
        for k, lbl, pn, pa, tr, te, ln, lf, lk in specs
    ]
    regimes_p16 = [
        _eval_competing_risk_regime(k, lbl, pn, pa, tr, te, n_dot_b_p16, n_dot_a_p16, lam_nat_yr=ln, lam_flare_yr=lf, lam_kess_yr=lk)
        for k, lbl, pn, pa, tr, te, ln, lf, lk in specs
    ]

    # Sensitivity grid over T_esc (100..1000 yr) across k=1 (memoryless) vs k=4 (multi-milestone)
    t_esc_sweep_yr = [100.0, 150.0, 250.0, 400.0, 600.0, 800.0, 1000.0]
    sweep = {}
    for s_key, pn, pa, tr, ln, lf, lk in (
        ("benign", 0.0005, 0.010, 1000.0, lam_nat_earth, 0.0, 0.0),
        ("ord_moderate", 0.001, 0.130, 400.0, lam_nat_earth, 0.0, 0.0),
        ("ord_tight_res", 0.001, 0.130, 200.0, lam_nat_earth, 0.0, 0.0),
        ("elevated_race", 0.050, 0.250, 300.0, lam_nat_earth, 0.0, 0.0),
        ("active_nat_10x", 0.001, 0.130, 250.0, 10.0 * lam_nat_earth, 0.0, 0.0),
        ("kessler_flare", 0.001, 0.130, 250.0, lam_nat_earth, lam_flare_x700, lam_kessler_leo),
    ):
        sweep[s_key] = [
            {
                "t_esc_yr": te,
                "k4": _eval_competing_risk_regime(s_key, s_key, pn, pa, tr, te, n_dot_b_med, n_dot_a_med, lam_nat_yr=ln, lam_flare_yr=lf, lam_kess_yr=lk, k_stages=4),
                "k1": _eval_competing_risk_regime(s_key, s_key, pn, pa, tr, te, n_dot_b_med, n_dot_a_med, lam_nat_yr=ln, lam_flare_yr=lf, lam_kess_yr=lk, k_stages=1),
            }
            for te in t_esc_sweep_yr
        ]

    nat_horizons = {
        "lam_nat_mason_yr": lam_nat_low,
        "lam_nat_rougier_yr": lam_nat_earth,
        "lam_mass_ext_10km_lip_yr": lam_mass_ext,
        "mass_ext_mean_interval_myr": (1.0 / lam_mass_ext) / 1.0e6,
        "prob_hit_250yr_rougier": 1.0 - math.exp(-lam_nat_earth * 250.0),
        "prob_hit_800yr_rougier": 1.0 - math.exp(-lam_nat_earth * 800.0),
        "expected_hits_1myr_mason": lam_nat_low * 1.0e6,
        "expected_hits_1myr_rougier": lam_nat_earth * 1.0e6,
        "prob_ge1_hit_1myr_mason": 1.0 - math.exp(-lam_nat_low * 1.0e6),
        "expected_mass_ext_100myr": lam_mass_ext * 100.0e6,
    }

    return {
        "n_dot_b_med": n_dot_b_med,
        "n_dot_a_med": n_dot_a_med,
        "n_dot_b_p16": n_dot_b_p16,
        "n_dot_a_p16": n_dot_a_p16,
        "t_spring_yr": 5.0e9,
        "l_plat_fiducial_yr": 1.0e6,
        "c95": 3.00,
        "regimes_median": regimes_med,
        "regimes_rare_p16": regimes_p16,
        "t_esc_sweep": sweep,
        "natural_geological_reset_horizons": nat_horizons,
    }


def additional_empirical_filters() -> dict:
    """Data-backed secondary/upstream astrophysical filters & climate caveats.

    Evaluates:
      1. Close binary disk truncation (Raghavan+2010 multiplicity & log-normal P(d) with
         mu=5.03, sigma=2.28 combined with Kraus+2016 a_cut=47 AU, S_bin=0.34 suppression).
      2. Mantle mineralogy vs carbon worlds (Brewer & Fischer 2017, N=849 Keck/HIRES FGK:
         C/O>1 <= 0.13% negligible; ~60% Earth-like 1<=Mg/Si<2 vs ~40% silica-rich Mg/Si<1).
      3. Solar-type superflares (Notsu+2019; Okamoto+2021 Kepler+Gaia: ~7e33 erg every 3,000 yr,
         ~1e34 erg every 6,000 yr) as selective electrical-grid / LEO resets.
      4. Secondary debated axial-obliquity stabilization (Laskar et al. 1993).
    """
    f_single = 0.56
    f_mult = 0.44
    mu_logp = 5.03
    sig_logp = 2.28
    m_tot_msun = 1.50

    def _bin_stats(a_au: float, s_bin: float) -> tuple[float, float, float]:
        p_d = math.sqrt((a_au ** 3) / m_tot_msun) * 365.25
        z_b = (math.log10(p_d) - mu_logp) / sig_logp
        f_in = 0.5 * (1.0 + math.erf(z_b / math.sqrt(2.0)))
        surv = f_single + f_mult * ((1.0 - f_in) + f_in * s_bin)
        return p_d, f_in, surv

    p_cut_d, frac_bin_inside_47au, f_bin_sys_surv = _bin_stats(47.0, 0.34)
    # Kraus et al. (2016) quoted 1-sigma bounds: a_cut = 47 +59/-23 AU, S_bin = 0.34 +0.14/-0.15
    _, f_in_lo, surv_hi_loose = _bin_stats(24.0, 0.48)
    _, f_in_hi, surv_lo_strict = _bin_stats(106.0, 0.19)

    tau_x700 = 3000.0
    tau_x1000 = 6000.0
    lam_x700 = 1.0 / tau_x700
    lam_x1000 = 1.0 / tau_x1000

    return {
        "binary_truncation": {
            "f_single_raghavan": f_single,
            "f_mult_raghavan": f_mult,
            "a_cut_au_kraus": 47.0,
            "p_cut_days": p_cut_d,
            "frac_binaries_inside_47au": frac_bin_inside_47au,
            "frac_binaries_inside_bracket": [f_in_lo, f_in_hi],
            "s_bin_kraus": 0.34,
            "system_weighted_survival_frac": f_bin_sys_surv,
            "system_weighted_survival_bracket": [surv_lo_strict, surv_hi_loose],
            "system_weighted_suppression_frac": 1.0 - f_bin_sys_surv,
            "moe19_feh_survival": {
                "feh_minus_1p0": moe19_binary_survival(-1.0)[1],
                "feh_minus_0p44_outer": moe19_binary_survival(-0.44)[1],
                "feh_0p0_solar": moe19_binary_survival(0.0)[1],
                "feh_plus_0p5_inner": moe19_binary_survival(0.5)[1],
            },
        },
        "mantle_mineralogy_brewer2017": {
            "sample_n": 849,
            "c_over_o_gt_1_upper_frac": 0.0013,
            "mgsi_earthlike_1_to_2_frac": 0.60,
            "mgsi_quartz_rich_lt_1_frac": 0.40,
        },
        "kepler_superflares_okamoto2021": {
            "tau_x700_yr": tau_x700,
            "tau_x1000_yr": tau_x1000,
            "prob_x700_100yr": 1.0 - math.exp(-lam_x700 * 100.0),
            "prob_x1000_100yr": 1.0 - math.exp(-lam_x1000 * 100.0),
            "prob_x700_250yr": 1.0 - math.exp(-lam_x700 * 250.0),
            "prob_x700_800yr": 1.0 - math.exp(-lam_x700 * 800.0),
            "prob_x1000_250yr": 1.0 - math.exp(-lam_x1000 * 250.0),
            "prob_x1000_800yr": 1.0 - math.exp(-lam_x1000 * 800.0),
            "expected_x700_hits_1myr": lam_x700 * 1.0e6,
            "expected_x1000_hits_1myr": lam_x1000 * 1.0e6,
        },
        "kessler_leo_closure": {
            "citation": "Kessler & Cour-Palais (1978, JGR 83, A6, 2637)",
            "tau_congested_yr": 300.0,
            "mechanism": "endogenous Branch A LEO lockout preserving surface Branch B/plateau",
        },
        "moon_obliquity_stability": {
            "citation": "Laskar, Joutel & Robutel (1993, Nature 361, 615)",
            "status": "secondary_debated_climate_factor",
        },
    }


def explore_open_bounds(t_grid: np.ndarray) -> dict:
    """Quantify the three explicit open bounds and structural sensitivity checks."""
    radial_matrix = []
    for sfh_mode in ("md14_uniform", "empirical_inside_out", "empirical_inside_out_rgb"):
        use_moe = sfh_mode == "empirical_inside_out_rgb"
        for cut in ("full", "thin_disk_z_le_0p5", "tight_age_err_le_1p5"):
            for r_d in (2.1, 2.6, 3.1):
                prof = compute_radial_ghz_profiles(
                    t_grid,
                    r_scale_kpc=r_d,
                    sample_cut=cut,
                    sfh_mode=sfh_mode,
                    moe_binary_corr=use_moe,
                )
                peak_z = max(prof, key=lambda z: z["rel_ring_yield_vs_solar"])
                bulge_z = next(z for z in prof if z["key"] == "bulge_inner")
                outer_z = next(z for z in prof if z["key"] == "far_outer_disk")
                radial_matrix.append({
                    "sfh_mode": sfh_mode,
                    "moe_binary_corr": use_moe,
                    "sample_cut": cut,
                    "r_scale_kpc": r_d,
                    "peak_zone_key": peak_z["key"],
                    "peak_r_mid_kpc": peak_z["r_mid_kpc"],
                    "peak_rel_ring": peak_z["rel_ring_yield_vs_solar"],
                    "bulge_rel_per_star": bulge_z["rel_per_star_vs_solar"],
                    "bulge_rel_ring": bulge_z["rel_ring_yield_vs_solar"],
                    "outer_rel_per_star": outer_z["rel_per_star_vs_solar"],
                    "outer_rel_ring": outer_z["rel_ring_yield_vs_solar"],
                    "peak_over_outer_ring": peak_z["rel_ring_yield_vs_solar"] / max(outer_z["rel_ring_yield_vs_solar"], 1e-12),
                })

    # Salaris [M/H] harmonized radial inside-out check
    radial_io_mh = compute_radial_ghz_profiles(t_grid, r_scale_kpc=2.6, sample_cut="full", sfh_mode="empirical_inside_out", metallicity_scale="mh_salaris")
    io_mh_peak = max(radial_io_mh, key=lambda z: z["rel_ring_yield_vs_solar"])
    io_mh_outer = next(z for z in radial_io_mh if z["key"] == "far_outer_disk")
    io_mh_bulge = next(z for z in radial_io_mh if z["key"] == "bulge_inner")

    nasa = load_nasa_exoplanets()
    kep = load_kepler_dr25()
    exo_teff = nasa["host_teff_splits"]
    hsu = load_hsu2019_fgk()

    n_rocky = [p for p in nasa["small_planets"] if p["rad_earth"] <= 1.6]
    tw_ssto_small = sum(
        1 for p in nasa["small_planets"]
        if multistage_payload_fraction(leo_delta_v_m_s(p["mass_earth"], p["rad_earth"], "constant_tw"), 1) == 0.0
    ) / float(len(nasa["small_planets"]))
    tw_ssto_rocky = sum(
        1 for p in n_rocky
        if multistage_payload_fraction(leo_delta_v_m_s(p["mass_earth"], p["rad_earth"], "constant_tw"), 1) == 0.0
    ) / float(len(n_rocky))

    stellar_surveys = [
        ("Price+2020 (50 pc, N=1,327, >=2e12 W)", 1327, 2.0e12),
        ("Wlodarczyk+20 (50 pc, N=1,513, >=1e13 W)", 1513, 1.0e13),
        ("Wlodarczyk+20 (1 kpc MS, N=19,011, >=7.2e15 W)", 19011, 7.2e15),
        ("Wlodarczyk+20 (10 kpc All, N=288,315, >=7.1e17 W)", 288315, 7.1e17),
    ]
    ln20 = -math.log(0.05)
    seti_grid = []
    for d_duty, omega_frac in ((1.0, 1.0), (0.1, 1.0), (0.1, 0.1), (0.01, 0.1)):
        f_det = d_duty * omega_frac
        row = {
            "duty_cycle": d_duty,
            "beaming_frac": omega_frac,
            "f_detect": f_det,
            "ceilings": {},
            "extragalactic_type3_f95_per_gal": min(1.0, ln20 / (100000.0 * d_duty)),
        }
        for s_name, n_obs, eirp in stellar_surveys:
            f95 = min(1.0, ln20 / (float(n_obs) * f_det))
            row["ceilings"][s_name] = {
                "eirp_w": eirp,
                "f95_intrinsic_per_star": f95,
                "max_active_mw_1e11_stars": f95 * 1.0e11,
            }
        seti_grid.append(row)

    rate_degeneracy = [
        {
            "rate_per_yr": r_b,
            **lifetime_tail_escape_bound(rate_per_yr=r_b, l_trap_yr=500.0, l_post_yr=1.0e7, max_active_mw_95=3.00),
        }
        for r_b in (1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3)
    ]

    jp = hypothesis_joint_posterior()

    return {
        "bound1_radial": radial_matrix,
        "bound1_salaris_io": {
            "peak_zone_key": io_mh_peak["key"],
            "peak_r_mid_kpc": io_mh_peak["r_mid_kpc"],
            "peak_rel_ring": io_mh_peak["rel_ring_yield_vs_solar"],
            "bulge_rel_per_star": io_mh_bulge["rel_per_star_vs_solar"],
            "outer_rel_per_star": io_mh_outer["rel_per_star_vs_solar"],
            "outer_rel_ring": io_mh_outer["rel_ring_yield_vs_solar"],
        },
        "bound2_nasa_teff": exo_teff,
        "bound2_hsu_brackets": hsu["upper_limit_brackets"],
        "bound2_hsu_spectral_types": hsu["exopag_spectral_types"],
        "bound2_mr_scatter": {
            "kepler_p50_small_base": kep["period_cuts"]["p_le_50d"]["small_r_le_2p5_bimodal"]["debiased_frac_ssto_impossible"],
            "kepler_p50_small_scatter_0p25": kep["period_cuts"]["p_le_50d"]["small_r_le_2p5_bimodal"]["debiased_frac_ssto_impossible_scatter_0p25dex"],
            "hsu_64d_small_base": hsu["regimes"]["fgk_0p5_64d_small_0p75_2p5"]["frac_ssto_impossible"],
            "hsu_64d_small_scatter_0p25": hsu["regimes"]["fgk_0p5_64d_small_0p75_2p5"]["frac_ssto_impossible_scatter_0p25dex"],
            "hsu_64d_rocky_base": hsu["regimes"]["fgk_0p5_64d_rocky_0p75_1p5"]["frac_ssto_impossible"],
            "hsu_64d_rocky_scatter_0p25": hsu["regimes"]["fgk_0p5_64d_rocky_0p75_1p5"]["frac_ssto_impossible_scatter_0p25dex"],
        },
        "bound2_two_sided_comparison": two_sided_planetary_window(),
        "bound2_gravity_loss_tw": {"small_ssto_imp_tw": tw_ssto_small, "rocky_ssto_imp_tw": tw_ssto_rocky},
        "bound3_seti_tradeoff": seti_grid,
        "bound3_seti_benchmarks": seti_upper_bound_limits(),
        "bound3_rate_degeneracy": rate_degeneracy,
        "bound_imf_horizon": imf_horizon_sensitivity(),
        "joint_posterior": jp,
        "extension_bounds": (ext := physical_extension_bounds(joint=jp)),
        "surviving_worlds": (sw := competing_risks_surviving_worlds(joint=jp)),
        "bottleneck_catalog": bottleneck_ledger_catalog(joint=jp, ext=ext, sw=sw),
        "additional_filters": additional_empirical_filters(),
    }


def bottleneck_ledger_catalog(
    joint: dict | None = None,
    ext: dict | None = None,
    sw: dict | None = None,
) -> dict:
    """Build a complete per-bottleneck throughput ledger and mixed-fate Galactic/Universal catalog.

    Explicitly separates pre-metallurgical biospheres (below the fire/O2 wall: zero nuclear,
    AI, Kessler, or fossil-plateau exposure) from post-metallurgical worlds (Branch B surface-locked
    vs Branch A launchable), preserving exact conservation across biological outcomes.
    """
    jp = joint if joint is not None else hypothesis_joint_posterior()
    ex = ext if ext is not None else physical_extension_bounds(joint=jp)
    surv_w = sw if sw is not None else competing_risks_surviving_worlds(joint=jp)
    cond = jp["conditioned_null_c95"]
    cs = ex["cosmic_scaling"]
    n_mw_lc = cs["n_mw_equiv_lightcone_cosmic_spring"]
    n_mw_t0 = cs["n_mw_equiv_particle_horizon_t0"]

    stages = [
        ("0_stellar_systems", "Stellar systems formed (SFR / <M_sys>)", "MW SFR + Chabrier + Raghavan", "N/A", "Pre-stellar", cond["n_dot_raw_sys_p16_50_84"]),
        ("1_binary_survived", "Wide/single surviving systems (Kraus+16)", "Kraus+16 <47 AU + Moe+19", "~85.7% (solar)", "Disk truncation", cond["n_dot_star_p16_50_84"]),
        ("2_gk_dwarfs", "Long-lived G/K dwarf hosts (0.50-1.25 M_sun)", "Chabrier (2003) + Luger+15", "16.5% [12-22%]", "MS lifetime / XUV", cond["n_dot_gk_p16_50_84"]),
        ("3_lgrb_survived", "Epochs surviving Cosmic-Noon LGRB reset", "APOGEE+Gaia + PJ14 LGRB", "45-90% (Solar 5Gyr)", "LGRB sterilization", cond["n_dot_lgrb_p16_50_84"]),
        ("4_metallicity_zcrit", "Super-Z_crit geodynamo/rocky systems", "APOGEE+Gaia / Salaris GCS", "75-95% (>=0.38 Z_sun)", "Core/planet chemistry", cond["n_dot_z_p16_50_84"]),
        ("5_rocky_hz", "Temperate rocky HZ planets (R<=1.6 R_E)", "Hsu+2019 FGK MES+vetting", "10-55% per GK", "Atmosphere / H/He wall", cond["n_dot_hz_rocky_p16_50_84"]),
        ("6_living_biospheres", "Living biospheres (f_bio, C95-conditioned)", "Unmeasured prior [1e-3, 1]", f"{cond['f_bio_med_p16_p84'][1]*100:.1f}% cond. med", "Pre-tech nat resets only", cond["n_dot_bio_p16_50_84"]),
        ("7a_pre_metallurgical", "Pre-metallurgical / aquatic (1 - f_O2,land)", "Belcher+10; Balbi+24; Lingam+19", f"{(1.0-cond['f_o2_land_med_p16_p84'][1])*100:.1f}% of bio", "Natural resets ONLY (tau_ME=21.4Myr)", cond["n_dot_pre_metal_p16_50_84"]),
        ("7b_metallurgical_total", "Industrial / fire-capable total (Branch B)", "O2>=16-18% + subaerial ores", f"{cond['f_o2_land_med_p16_p84'][1]*100:.1f}% cond. med", "Nuc + AI + Nat + Plateau", cond["n_dot_b_p16_50_84"]),
        ("8a_surface_locked_b", "High-Delta-v SSTO-blocked (Branch B - A)", "NASA ps / Kepler / Hsu+19", f"{(1.0-cond['f_ssto_launch_med_p16_p84'][1])*100:.1f}% of B", "Nuc+AI+Nat+Plateau (kess=0)", cond["n_dot_surf_p16_50_84"]),
        ("8b_launch_capable_a", "Low-Delta-v orbital-capable (Branch A)", "Delta-v<=11.14 km/s + Retention", f"{cond['f_ssto_launch_med_p16_p84'][1]*100:.1f}% of B", "Full race (+Kessler/Flare)", cond["n_dot_a_p16_50_84"]),
    ]

    stage_rows = []
    for key, label, anchor, frac_str, applies, pcts in stages:
        r_med = pcts[1]
        stage_rows.append({
            "key": key,
            "stage": label,
            "empirical_anchor": anchor,
            "pass_fraction": frac_str,
            "active_threats": applies,
            "mw_rate_per_yr_p16_50_84": pcts,
            "mw_5gyr_cumulative_med": r_med * 5.0e9,
            "mw_conc_at_1myr_med": r_med * 1.0e6,
            "lightcone_conc_1myr_med": r_med * 1.0e6 * n_mw_lc,
        })

    # Mixed-fate biological catalog: conserve total biological throughput r_bio_cond_med identically
    r_bio_cond_med = cond["n_dot_bio_p16_50_84"][1]
    r_pre_marginal_med = cond["n_dot_pre_metal_p16_50_84"][1]
    r_b_med = cond["n_dot_b_p16_50_84"][1]
    r_a_med = cond["n_dot_a_p16_50_84"][1]
    r_surf_med = max(0.0, r_b_med - r_a_med)
    r_pre_cons = max(0.0, r_bio_cond_med - r_b_med)

    mixed_regimes = {}
    tau_me_yr = surv_w["natural_geological_reset_horizons"]["mass_ext_mean_interval_myr"] * 1.0e6  # ~21.4 Myr ceiling
    for rm in surv_w["regimes_median"]:
        rate_esc = rm["rate_esc_per_yr"]
        rate_plat_a = rm["rate_plat_a_per_yr"]
        rate_plat_surf = rm["rate_plat_surf_per_yr"]
        rate_anth = rm["rate_ext_anth_total_per_yr"]
        rate_nat = rm["rate_ext_nat_total_per_yr"]
        # Normalize Branch B sub-channels to exact r_b_med so pre_cons + Branch_B == r_bio_cond_med
        sum_b = rate_esc + rate_plat_a + rate_plat_surf + rate_anth + rate_nat
        scale_b = r_b_med / max(sum_b, 1e-30)
        rate_esc *= scale_b
        rate_plat_a *= scale_b
        rate_plat_surf *= scale_b
        rate_anth *= scale_b
        rate_nat *= scale_b
        tot_bio_sum = r_pre_cons + rate_esc + rate_plat_a + rate_plat_surf + rate_anth + rate_nat

        categories = [
            {
                "category": "Pre-metallurgical / aquatic biospheres",
                "threats_active": "Natural mass extinctions ONLY (0 tech/Kessler)",
                "mw_rate_per_yr": r_pre_cons,
                "share_of_bio": r_pre_cons / tot_bio_sum,
                "mw_5gyr_cum": r_pre_cons * 5.0e9,
                "mw_conc_1myr": r_pre_cons * 1.0e6,
                "mw_conc_natural_21myr": r_pre_cons * tau_me_yr,
                "lightcone_conc_1myr": r_pre_cons * 1.0e6 * n_mw_lc,
                "em_detectable": False,
            },
            {
                "category": "Branch B surface-locked living plateaus",
                "threats_active": "Nuc+AI+Nat+Resource (Kessler=0, P_esc=0)",
                "mw_rate_per_yr": rate_plat_surf,
                "share_of_bio": rate_plat_surf / tot_bio_sum,
                "mw_5gyr_cum": rate_plat_surf * 5.0e9,
                "mw_conc_1myr": rate_plat_surf * 1.0e6,
                "lightcone_conc_1myr": rate_plat_surf * 1.0e6 * n_mw_lc,
                "em_detectable": False,
            },
            {
                "category": "Branch A grounded living plateaus",
                "threats_active": "Nuc+AI+Nat+Resource (+Kessler LEO lock)",
                "mw_rate_per_yr": rate_plat_a,
                "share_of_bio": rate_plat_a / tot_bio_sum,
                "mw_5gyr_cum": rate_plat_a * 5.0e9,
                "mw_conc_1myr": rate_plat_a * 1.0e6,
                "lightcone_conc_1myr": rate_plat_a * 1.0e6 * n_mw_lc,
                "em_detectable": False,
            },
            {
                "category": "Branch A off-world escaped societies",
                "threats_active": "Survived climb; C95 bounds loud L_post",
                "mw_rate_per_yr": rate_esc,
                "share_of_bio": rate_esc / tot_bio_sum,
                "mw_5gyr_cum": rate_esc * 5.0e9,
                "mw_conc_1myr": rate_esc * 1.0e6,
                "lightcone_conc_1myr": rate_esc * 1.0e6 * n_mw_lc,
                "em_detectable": True,
                "max_loud_l_post_yr": rm["max_post_escape_leakage_yr_at_c95"],
            },
            {
                "category": "Anthropogenic extinction (Nuc + AI/Bio)",
                "threats_active": "Only post-metallurgical worlds (0 below wall)",
                "mw_rate_per_yr": rate_anth,
                "share_of_bio": rate_anth / tot_bio_sum,
                "mw_5gyr_cum": rate_anth * 5.0e9,
                "mw_conc_1myr": 0.0,
                "lightcone_conc_1myr": 0.0,
                "em_detectable": False,
            },
            {
                "category": "Natural extinction/reset during climb (VEI-8/Bolide)",
                "threats_active": "Active during industrial race",
                "mw_rate_per_yr": rate_nat,
                "share_of_bio": rate_nat / tot_bio_sum,
                "mw_5gyr_cum": rate_nat * 5.0e9,
                "mw_conc_1myr": 0.0,
                "lightcone_conc_1myr": 0.0,
                "em_detectable": False,
            },
        ]
        mixed_regimes[rm["key"]] = {
            "label": rm["label"],
            "tot_bio_rate_per_yr": tot_bio_sum,
            "categories": categories,
            "spacelike_t0_active_med": cs["universe_spacelike_t0_active_med_p16_p84"][0],
            "lightcone_active_med": cs["universe_lightcone_active_med_p16_p84"][0],
        }

    return {
        "n_mw_lightcone_eff": n_mw_lc,
        "n_mw_spacelike_t0": n_mw_t0,
        "tau_mass_ext_yr": tau_me_yr,
        "r_bio_cond_med": r_bio_cond_med,
        "r_pre_metal_med": r_pre_marginal_med,
        "r_pre_metal_conserved": r_pre_cons,
        "r_b_cond_med": r_b_med,
        "r_a_cond_med": r_a_med,
        "r_surf_cond_med": r_surf_med,
        "stage_catalog": stage_rows,
        "mixed_regimes": mixed_regimes,
    }
