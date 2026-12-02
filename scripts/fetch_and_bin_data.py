#!/usr/bin/env python3
"""Fetch and process empirical Milky Way stellar and NASA Exoplanet Archive datasets.

Sources:
  1. Queiroz et al. (2023), A&A 673, A155 (VizieR J/A+A/673/A155/apogee17):
     StarHorse Bayesian ages, metallicities, and distances for APOGEE DR17 + Gaia EDR3.
  2. Casagrande et al. (2011), A&A 530, A138 (VizieR J/A+A/530/A138/catalog):
     Geneva-Copenhagen Survey (GCS) solar-neighborhood FGK stars.
  3. NASA Exoplanet Archive Planetary Systems (`ps`, `default_flag=1`) via IPAC TAP:
     Confirmed exoplanets with >=3-sigma measured mass & radius (no upper limits,
     bulk density <= 20 g/cm^3).

Writes compact JSON tables under ``data/`` with raw-file SHA-256 checksums so all
modeling, plotting, and tests execute deterministically offline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tarfile
import urllib.parse
import urllib.request
import numpy as np

VIZIER_APOGEE_URL = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
    "-source=J/A+A/673/A155/apogee17"
    "&-out=GLON,GLAT,Dist50,Met50,Age16,Age50,Age84,AgeFlag,OutputFlag"
    "&Age50=>0&-out.max=unlimited"
)

VIZIER_GCS_URL = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
    "-source=J/A+A/530/A138/catalog"
    "&-out=%5BFe/H%5D,%5Ba/Fe%5D,ageMLP&-out.max=unlimited"
)

NASA_TAP_QUERY = (
    "select pl_name,hostname,pl_rade,pl_radeerr1,pl_radeerr2,"
    "pl_bmasse,pl_bmasseerr1,pl_bmasseerr2,pl_bmasselim,pl_bmassprov,"
    "pl_dens,pl_eqt,pl_insol,st_met,st_age,st_teff,discoverymethod "
    "from ps where default_flag=1 and pl_rade is not null and pl_bmasse is not null "
    "and pl_rade > 0 and pl_bmasse > 0 and (pl_bmasselim = 0 or pl_bmasselim is null)"
)
NASA_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    + urllib.parse.urlencode({"query": NASA_TAP_QUERY, "format": "csv"})
)

KEPLER_DR25_QUERY = (
    "select kepoi_name,kepler_name,koi_disposition,koi_score,koi_period,"
    "koi_prad,koi_prad_err1,koi_prad_err2,koi_srad,koi_smass,koi_steff,"
    "koi_teq,koi_insol,koi_model_snr from q1_q17_dr25_koi "
    "where koi_disposition in ('CONFIRMED','CANDIDATE') and koi_score >= 0.9 "
    "and koi_prad is not null and koi_period is not null "
    "and koi_srad is not null and koi_smass is not null"
)
KEPLER_DR25_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    + urllib.parse.urlencode({"query": KEPLER_DR25_QUERY, "format": "csv"})
)

ASTRONN_DR17_URL = (
    "https://data.sdss.org/sas/dr17/apogee/vac/apogee-astronn/apogee_astroNN-DR17.fits"
)

G_SUN_SI = 1.3271244e20
R_SUN_SI = 6.957e8
DAY_SEC = 86400.0

T_UNIVERSE_GYR = 13.80
R_SUN_KPC = 8.20

G0_M_S2 = 9.80665
VE_HYDROLOX_M_S = 450.0 * G0_M_S2
STAGE_INERT_FRAC = 0.08


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "cosmic-spring-pipeline/1.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        out.write(resp.read())


def compute_bins(tb: np.ndarray, met: np.ndarray, z_crit: float = 0.38, kappa: float = 15.0) -> list[dict]:
    edges = np.arange(0.0, 14.01, 1.0)
    zrel = 10.0 ** met
    bins = []
    for k in range(len(edges) - 1):
        lo, hi = float(edges[k]), float(edges[k + 1])
        m = (tb >= lo) & (tb < hi)
        n = int(np.sum(m))
        if n == 0:
            bins.append({"t_lo": lo, "t_hi": hi, "t_mid": 0.5 * (lo + hi), "n": 0})
            continue
        mk = met[m]
        zk = zrel[m]
        f_rocky = 1.0 / (1.0 + np.exp(-kappa * (zk - z_crit)))
        bins.append({
            "t_lo": lo,
            "t_hi": hi,
            "t_mid": 0.5 * (lo + hi),
            "n": n,
            "met_p16": round(float(np.percentile(mk, 16)), 4),
            "met_p50": round(float(np.median(mk)), 4),
            "met_p84": round(float(np.percentile(mk, 84)), 4),
            "z_p16": round(float(np.percentile(zk, 16)), 4),
            "z_p50": round(float(np.median(zk)), 4),
            "z_p84": round(float(np.percentile(zk, 84)), 4),
            "frac_above_zcrit": round(float(np.mean(zk >= z_crit)), 4),
            "f_rocky_mean": round(float(np.mean(f_rocky)), 4),
        })
    return bins


def parse_apogee_starhorse(tsv_path: str) -> dict:
    tb_all, met_all, r_all, z_all = [], [], [], []
    total_rows = 0
    with open(tsv_path, "r", encoding="utf-8") as f:
        hdr = False
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if not hdr:
                hdr = True
                continue
            if line.startswith("deg") or line.startswith("---"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            total_rows += 1
            if parts[8].strip() != "":
                continue
            try:
                glon, glat, dist, met, a16, a50, a84 = map(float, parts[:7])
            except ValueError:
                continue
            if not (0.0 < a50 <= T_UNIVERSE_GYR and 0.5 * (a84 - a16) <= 2.0):
                continue
            l_rad, b_rad = math.radians(glon), math.radians(glat)
            x = R_SUN_KPC - dist * math.cos(b_rad) * math.cos(l_rad)
            y = dist * math.cos(b_rad) * math.sin(l_rad)
            r_gal = math.hypot(x, y)
            z_gal = dist * math.sin(b_rad)
            tb_all.append(T_UNIVERSE_GYR - a50)
            met_all.append(met)
            r_all.append(r_gal)
            z_all.append(z_gal)

    tb_np = np.array(tb_all)
    met_np = np.array(met_all)
    r_np = np.array(r_all)
    z_np = np.array(z_all)
    ghz_mask = (r_np >= 6.5) & (r_np <= 9.5) & (np.abs(z_np) <= 1.5)
    return {
        "source": "Queiroz et al. (2023), A&A 673, A155, VizieR J/A+A/673/A155/apogee17",
        "doi": "10.26093/cds/vizier.36730155",
        "url": VIZIER_APOGEE_URL,
        "raw_tsv_sha256": sha256_file(tsv_path),
        "raw_parsed_rows": total_rows,
        "quality_cuts": "OutputFlag == '', 0 < Age50 <= 13.8 Gyr, 0.5*(Age84-Age16) <= 2.0 Gyr",
        "n_clean_total": int(len(tb_np)),
        "solar_annulus_cut": "6.5 <= R_Gal <= 9.5 kpc, |Z_Gal| <= 1.5 kpc (R_sun = 8.2 kpc)",
        "n_solar_annulus": int(np.sum(ghz_mask)),
        "bins_all_clean": compute_bins(tb_np, met_np),
        "bins_solar_annulus": compute_bins(tb_np[ghz_mask], met_np[ghz_mask]),
    }


def _salaris_mh(feh: np.ndarray, afe: np.ndarray) -> np.ndarray:
    """Salaris, Chieffi & Straniero (1993) [alpha/Fe] -> total metallicity [M/H] calibration."""
    afe_clip = np.clip(afe, -0.8, 1.0)
    return feh + np.log10(0.638 * (10.0 ** afe_clip) + 0.362)


def parse_casagrande_gcs(tsv_path: str) -> dict:
    tb_list, feh_list, mh_list = [], [], []
    n_with_alpha = 0
    total_rows = 0
    with open(tsv_path, "r", encoding="utf-8") as f:
        hdr = False
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if not hdr:
                hdr = True
                continue
            if line.startswith("[") or line.startswith("---"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            total_rows += 1
            try:
                if len(parts) >= 3:
                    feh = float(parts[0])
                    age = float(parts[2])
                    afe_s = parts[1].strip()
                    afe = float(afe_s) if afe_s else None
                else:
                    feh, age = float(parts[0]), float(parts[1])
                    afe = None
            except ValueError:
                continue
            if 0.0 < age <= T_UNIVERSE_GYR:
                tb_list.append(T_UNIVERSE_GYR - age)
                feh_list.append(feh)
                if afe is not None and -0.8 <= afe <= 0.8:
                    n_with_alpha += 1
                    mh_list.append(float(_salaris_mh(np.array([feh]), np.array([afe]))[0]))
                else:
                    mh_list.append(feh)

    tb_np = np.array(tb_list)
    feh_np = np.array(feh_list)
    mh_np = np.array(mh_list)
    return {
        "source": "Casagrande et al. (2011), A&A 530, A138, VizieR J/A+A/530/A138/catalog",
        "doi": "10.26093/cds/vizier.35300138",
        "url": VIZIER_GCS_URL,
        "raw_tsv_sha256": sha256_file(tsv_path),
        "raw_parsed_rows": total_rows,
        "quality_cuts": "0 < ageMLP <= 13.8 Gyr",
        "n_valid": int(len(tb_np)),
        "n_with_alpha": n_with_alpha,
        "bins": compute_bins(tb_np, feh_np),
        "bins_mh_salaris": compute_bins(tb_np, mh_np),
    }


def _stage_payload(delta_v_m_s: float, n_stages: int) -> float:
    r_stage = math.exp((delta_v_m_s / n_stages) / VE_HYDROLOX_M_S)
    if STAGE_INERT_FRAC * r_stage >= 1.0:
        return 0.0
    per_stage = (1.0 - STAGE_INERT_FRAC * r_stage) / (r_stage * (1.0 - STAGE_INERT_FRAC))
    return float(per_stage ** n_stages)


def _subset_launch_summary(sub: list[dict], earth_pay3: float) -> dict:
    dvs = np.array([p["dv_leo_km_s"] for p in sub], dtype=float)
    p3s = np.array([p["pay3_frac"] for p in sub], dtype=float)
    ssto = np.array([p["ssto_frac"] for p in sub], dtype=float)
    return {
        "n": len(sub),
        "dv_leo_p16_km_s": round(float(np.percentile(dvs, 16)), 3),
        "dv_leo_p50_km_s": round(float(np.median(dvs)), 3),
        "dv_leo_p84_km_s": round(float(np.percentile(dvs, 84)), 3),
        "n_ssto_impossible": int(np.sum(ssto == 0.0)),
        "frac_ssto_impossible": round(float(np.mean(ssto == 0.0)), 4),
        "n_below_earth_pay3": int(np.sum(p3s < earth_pay3)),
        "frac_below_earth_pay3": round(float(np.mean(p3s < earth_pay3)), 4),
        "n_below_3pct_pay3": int(np.sum(p3s < 0.03)),
        "frac_below_3pct_pay3": round(float(np.mean(p3s < 0.03)), 4),
    }


def parse_nasa_exoplanets(csv_path: str) -> dict:
    clean_all = []
    raw_rows = 0
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw_rows += 1
            try:
                rad = float(r["pl_rade"])
                mass = float(r["pl_bmasse"])
                re1 = float(r["pl_radeerr1"])
                re2 = abs(float(r["pl_radeerr2"]))
                me1 = float(r["pl_bmasseerr1"])
                me2 = abs(float(r["pl_bmasseerr2"]))
            except (ValueError, TypeError):
                continue
            if max(re1, re2) <= 0.0 or max(me1, me2) <= 0.0:
                continue
            if (rad / max(re1, re2)) < 3.0 or (mass / max(me1, me2)) < 3.0:
                continue
            dens = float(r["pl_dens"]) if r["pl_dens"] else (mass / (rad ** 3) * 5.514)
            if dens > 20.0:
                continue
            eqt = float(r["pl_eqt"]) if r["pl_eqt"] else None
            insol = float(r["pl_insol"]) if r["pl_insol"] else None
            steff = float(r["st_teff"]) if r.get("st_teff") else None
            vesc = 11186.0 * math.sqrt(mass / rad)
            vorb = vesc / math.sqrt(2.0)
            grel = mass / (rad ** 2)
            dv_leo = vorb + 1500.0 * math.sqrt(grel)
            p1 = _stage_payload(dv_leo, 1)
            p3 = _stage_payload(dv_leo, 3)
            clean_all.append({
                "name": r["pl_name"],
                "rad_earth": round(rad, 4),
                "mass_earth": round(mass, 4),
                "dens_gcc": round(dens, 3),
                "eqt_k": round(eqt, 1) if eqt is not None else None,
                "insol_earth": round(insol, 3) if insol is not None else None,
                "st_teff_k": round(steff, 1) if steff is not None else None,
                "g_rel": round(grel, 3),
                "dv_leo_km_s": round(dv_leo / 1000.0, 3),
                "ssto_frac": round(p1, 6),
                "pay3_frac": round(p3, 6),
            })

    earth_dv = 11186.0 / math.sqrt(2.0) + 1500.0
    earth_pay3 = _stage_payload(earth_dv, 3)
    small = [p for p in clean_all if p["rad_earth"] <= 2.5]
    rocky_16 = [p for p in clean_all if p["rad_earth"] <= 1.6]
    dense_rocky = [p for p in clean_all if p["rad_earth"] <= 2.0 and p["dens_gcc"] >= 3.5]
    temperate_small = sorted(
        [
            p for p in small
            if (p["eqt_k"] is not None and 180.0 <= p["eqt_k"] <= 340.0)
            or (p["insol_earth"] is not None and 0.2 <= p["insol_earth"] <= 2.0)
        ],
        key=lambda x: x["dv_leo_km_s"],
    )

    def _by_teff(rows_list: list[dict], fgk: bool) -> list[dict]:
        return [
            p for p in rows_list
            if p["st_teff_k"] is not None and (p["st_teff_k"] >= 4000.0 if fgk else p["st_teff_k"] < 4000.0)
        ]

    return {
        "source": "NASA Exoplanet Archive Planetary Systems (ps, default_flag=1)",
        "url": NASA_TAP_URL,
        "raw_csv_sha256": sha256_file(csv_path),
        "raw_rows": raw_rows,
        "quality_cuts": "pl_bmasselim=0/null, mass>=3sigma, radius>=3sigma, rho<=20 g/cm^3",
        "temperate_cut": "180 <= pl_eqt <= 340 K or 0.2 <= pl_insol <= 2.0 S_Earth",
        "n_clean_total": len(clean_all),
        "earth_baseline_3stg_pay_frac": round(earth_pay3, 6),
        "subsets": {
            "small_r_le_2p5": _subset_launch_summary(small, earth_pay3),
            "rocky_r_le_1p6": _subset_launch_summary(rocky_16, earth_pay3),
            "dense_rocky_r_le_2p0_rho_ge_3p5": _subset_launch_summary(dense_rocky, earth_pay3),
            "temperate_small_r_le_2p5": _subset_launch_summary(temperate_small, earth_pay3),
        },
        "host_teff_splits": {
            "small_fgk_teff_ge_4000k": _subset_launch_summary(_by_teff(small, True), earth_pay3),
            "small_mdwarf_teff_lt_4000k": _subset_launch_summary(_by_teff(small, False), earth_pay3),
            "small_unclassified_teff_n": sum(1 for p in small if p["st_teff_k"] is None),
            "rocky_fgk_teff_ge_4000k": _subset_launch_summary(_by_teff(rocky_16, True), earth_pay3),
            "rocky_mdwarf_teff_lt_4000k": _subset_launch_summary(_by_teff(rocky_16, False), earth_pay3),
            "temperate_fgk_teff_ge_4000k": _subset_launch_summary(_by_teff(temperate_small, True), earth_pay3),
            "temperate_mdwarf_teff_lt_4000k": _subset_launch_summary(_by_teff(temperate_small, False), earth_pay3),
            "temperate_unclassified_teff_n": sum(1 for p in temperate_small if p["st_teff_k"] is None),
        },
        "small_planets": small,
        "temperate_small_planets": temperate_small,
    }


def _weighted_launch_metrics(
    rads: np.ndarray,
    weights: np.ndarray,
    earth_pay3: float,
    pure_rocky: bool = False,
    rng: np.random.Generator | None = None,
    n_mc: int = 400,
) -> dict:
    """Compute unweighted, geometric-debiased, and Otegi+2020 MC uncertainty launch fractions."""
    def _eval_params(a_r: float, b_r: float, a_v: float, b_v: float):
        if pure_rocky:
            masses = a_r * (rads ** b_r)
        else:
            masses = np.where(rads <= 1.6, a_r * (rads ** b_r), a_v * (rads ** b_v))
        grel = masses / (rads ** 2)
        dvs = (11186.0 * np.sqrt(masses / rads)) / math.sqrt(2.0) + 1500.0 * np.sqrt(grel)
        p1 = np.array([_stage_payload(float(dv), 1) for dv in dvs])
        p3 = np.array([_stage_payload(float(dv), 3) for dv in dvs])
        return dvs, p1, p3

    w = weights / np.sum(weights)
    dvs, p1, p3 = _eval_params(0.90, 3.45, 1.74, 1.58)
    # 7-point Gauss-Hermite quadrature for intrinsic planet-to-planet M(R) scatter (0.25 dex)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(7)
    gh_w_norm = gh_w / math.sqrt(math.pi)
    base_m = np.where(rads <= 1.6 if not pure_rocky else np.ones_like(rads, dtype=bool), 0.90 * (rads ** 3.45), 1.74 * (rads ** 1.58))
    scatter_ssto = np.zeros_like(rads)
    for x_k, w_k in zip(gh_x, gh_w_norm):
        m_k = base_m * (10.0 ** (math.sqrt(2.0) * 0.25 * float(x_k)))
        dv_k = (11186.0 * np.sqrt(m_k / rads)) / math.sqrt(2.0) + 1500.0 * np.sqrt(m_k / (rads ** 2))
        p1_k = np.array([_stage_payload(float(dv), 1) for dv in dv_k])
        scatter_ssto += float(w_k) * (p1_k == 0.0)

    ssto_mc, e3_mc, p3_mc = [], [], []
    if rng is not None:
        for _ in range(n_mc):
            ar = max(0.5, float(rng.normal(0.90, 0.06)))
            br = max(2.5, float(rng.normal(3.45, 0.12)))
            av = max(0.5, float(rng.normal(1.74, 0.38)))
            bv = max(1.0, float(rng.normal(1.58, 0.10)))
            _, p1_k, p3_k = _eval_params(ar, br, av, bv)
            ssto_mc.append(float(np.sum(w * (p1_k == 0.0))))
            e3_mc.append(float(np.sum(w * (p3_k < earth_pay3))))
            p3_mc.append(float(np.sum(w * (p3_k < 0.03))))

    return {
        "n": int(len(rads)),
        "med_radius_unweighted": round(float(np.median(rads)), 3),
        "med_dv_unweighted_km_s": round(float(np.median(dvs) / 1000.0), 3),
        "unweighted_frac_ssto_impossible": round(float(np.mean(p1 == 0.0)), 4),
        "unweighted_frac_below_earth_pay3": round(float(np.mean(p3 < earth_pay3)), 4),
        "unweighted_frac_below_3pct_pay3": round(float(np.mean(p3 < 0.03)), 4),
        "debiased_frac_ssto_impossible": round(float(np.sum(w * (p1 == 0.0))), 4),
        "debiased_frac_ssto_impossible_scatter_0p25dex": round(float(np.sum(w * scatter_ssto)), 4),
        "debiased_frac_below_earth_pay3": round(float(np.sum(w * (p3 < earth_pay3))), 4),
        "debiased_frac_below_3pct_pay3": round(float(np.sum(w * (p3 < 0.03))), 4),
        "debiased_ssto_p16_p84": [round(float(np.percentile(ssto_mc, 16)), 4), round(float(np.percentile(ssto_mc, 84)), 4)] if ssto_mc else None,
        "debiased_below_earth_p16_p84": [round(float(np.percentile(e3_mc, 16)), 4), round(float(np.percentile(e3_mc, 84)), 4)] if e3_mc else None,
        "debiased_below_3pct_p16_p84": [round(float(np.percentile(p3_mc, 16)), 4), round(float(np.percentile(p3_mc, 84)), 4)] if p3_mc else None,
    }


def parse_kepler_dr25(csv_path: str) -> dict:
    records = []
    raw_rows = 0
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw_rows += 1
            try:
                prad = float(r["koi_prad"])
                per = float(r["koi_period"])
                srad = float(r["koi_srad"])
                smass = float(r["koi_smass"])
                steff = float(r["koi_steff"])
                snr = float(r["koi_model_snr"])
            except (ValueError, TypeError):
                continue
            if not (0.5 <= prad <= 2.5 and 3500.0 <= steff <= 6800.0 and 0.1 <= srad <= 1.8 and snr >= 7.1 and 0.5 <= per <= 100.0):
                continue
            a_m = (G_SUN_SI * smass * ((per * DAY_SEC) ** 2) / (4.0 * math.pi ** 2)) ** (1.0 / 3.0)
            p_tr = min(1.0, (srad * R_SUN_SI) / a_m)
            records.append((prad, per, 1.0 / p_tr))

    earth_dv = 11186.0 / math.sqrt(2.0) + 1500.0
    earth_pay3 = _stage_payload(earth_dv, 3)
    rng = np.random.default_rng(42)

    out_periods = {}
    for pmax in (25.0, 50.0, 100.0):
        sub_all = [x for x in records if x[1] <= pmax]
        sub_rock = [x for x in sub_all if x[0] <= 1.6]
        out_periods[f"p_le_{int(pmax)}d"] = {
            "small_r_le_2p5_bimodal": _weighted_launch_metrics(
                np.array([x[0] for x in sub_all]), np.array([x[2] for x in sub_all]), earth_pay3, pure_rocky=False, rng=rng
            ),
            "rocky_r_le_1p6": _weighted_launch_metrics(
                np.array([x[0] for x in sub_rock]), np.array([x[2] for x in sub_rock]), earth_pay3, pure_rocky=True, rng=rng
            ),
        }

    return {
        "source": "NASA Exoplanet Archive Q1-Q17 DR25 KOI (koi_score>=0.9, CONFIRMED/CANDIDATE)",
        "url": KEPLER_DR25_URL,
        "raw_csv_sha256": sha256_file(csv_path),
        "raw_rows": raw_rows,
        "quality_cuts": "0.5<=Rp<=2.5 R_Earth, 3500<=Teff<=6800 K, Rstar<=1.8 R_Sun, MES/SNR>=7.1, 0.5<=P<=100 d",
        "mr_scaling": "Otegi et al. (2020) A&A 634, A43 rocky (R<=1.6) & volatile (R>1.6) with 400-draw parameter MC",
        "weight_method": "Inverse geometric transit probability w = a / R_star",
        "earth_baseline_3stg_pay_frac": round(earth_pay3, 6),
        "period_cuts": out_periods,
    }


def parse_apogee_astronn_radial(fits_path: str) -> dict:
    from astropy.io import fits  # local optional import only needed when re-binning FITS

    with fits.open(fits_path, memmap=True) as h:
        d = h[1].data
        n_raw = len(d)
        age = np.asarray(d["age_lowess_correct"], dtype=float)
        age_err = np.asarray(d["age_total_error"], dtype=float)
        galr = np.asarray(d["galr"], dtype=float)
        galz = np.asarray(d["galz"], dtype=float)
        feh = np.asarray(d["FE_H"], dtype=float)
        mgh = np.asarray(d["MG_H"], dtype=float)
        sih = np.asarray(d["SI_H"], dtype=float)
        feh_err = np.asarray(d["FE_H_ERR"], dtype=float)
        logg = np.asarray(d["LOGG"], dtype=float)

    afe_raw = 0.5 * ((mgh - feh) + (sih - feh))
    afe_valid = np.where(np.isfinite(afe_raw), afe_raw, 0.0)
    mh_salaris = _salaris_mh(feh, afe_valid)

    def _bin_zones(mask: np.ndarray, include_bins: bool = True) -> list[dict]:
        tb = T_UNIVERSE_GYR - age[mask]
        feh_c = feh[mask]
        mh_c = mh_salaris[mask]
        galr_c = galr[mask]
        out = []
        for key, label, rlo, rhi, rmid in radial_zones:
            mz = (galr_c >= rlo) & (galr_c < rhi)
            z_arr = 10.0 ** feh_c[mz]
            zmh_arr = 10.0 ** mh_c[mz]
            row = {
                "key": key,
                "label": label,
                "r_lo_kpc": rlo,
                "r_hi_kpc": rhi,
                "r_mid_kpc": round(float(np.median(galr_c[mz])), 3) if np.any(mz) else rmid,
                "n": int(np.sum(mz)),
                "feh_p16": round(float(np.percentile(feh_c[mz], 16)), 4),
                "feh_p50": round(float(np.median(feh_c[mz])), 4),
                "feh_p84": round(float(np.percentile(feh_c[mz], 84)), 4),
                "mh_salaris_p50": round(float(np.median(mh_c[mz])), 4),
                "frac_above_zcrit_all": round(float(np.mean(z_arr >= 0.38)), 4),
                "frac_above_zcrit_mh_all": round(float(np.mean(zmh_arr >= 0.38)), 4),
            }
            if include_bins:
                row["bins"] = compute_bins(tb[mz], feh_c[mz])
                row["bins_mh_salaris"] = compute_bins(tb[mz], mh_c[mz])
            out.append(row)
        return out

    base_mask = (
        np.isfinite(age) & np.isfinite(galr) & np.isfinite(galz) & np.isfinite(feh)
        & np.isfinite(age_err) & np.isfinite(logg) & np.isfinite(feh_err)
        & (age > 0.0) & (age <= T_UNIVERSE_GYR)
        & (age_err <= 2.5) & (feh_err <= 0.15)
        & (logg >= 0.5) & (logg <= 3.6)
        & (np.abs(galz) <= 2.0)
    )
    thin_mask = base_mask & (np.abs(galz) <= 0.5)
    tight_age_mask = base_mask & (age_err <= 1.5)

    radial_zones = [
        ("bulge_inner", "Bulge / Inner Bar (0-4 kpc)", 0.0, 4.0, 2.5),
        ("inner_disk", "Inner Disk (4-6 kpc)", 4.0, 6.0, 5.0),
        ("mid_inner_disk", "Mid-Inner Disk (6-7 kpc)", 6.0, 7.0, 6.5),
        ("solar_annulus", "Solar Annulus (7-9 kpc)", 7.0, 9.0, 8.2),
        ("outer_disk", "Outer Disk (9-11 kpc)", 9.0, 11.0, 10.0),
        ("flared_outer_disk", "Flared Outer Disk (11-13 kpc)", 11.0, 13.0, 12.0),
        ("far_outer_disk", "Far Outer Disk (13-18 kpc)", 13.0, 18.0, 14.5),
    ]
    zones_out = _bin_zones(base_mask, include_bins=True)

    return {
        "source": "APOGEE DR17 astroNN VAC (Leung & Bovy 2019; Mackereth et al. 2019; Abdurro'uf et al. 2022)",
        "url": ASTRONN_DR17_URL,
        "raw_fits_sha256": sha256_file(fits_path),
        "raw_rows": int(n_raw),
        "quality_cuts": "0<age_lowess_correct<=13.8 Gyr, age_total_error<=2.5 Gyr, FE_H_ERR<=0.15, 0.5<=LOGG<=3.6, |galz|<=2.0 kpc",
        "n_clean_total": int(np.sum(base_mask)),
        "radial_zones": zones_out,
        "sensitivity_cuts": {
            "thin_disk_z_le_0p5": {
                "n_clean_total": int(np.sum(thin_mask)),
                "zones": _bin_zones(thin_mask, include_bins=True),
            },
            "tight_age_err_le_1p5": {
                "n_clean_total": int(np.sum(tight_age_mask)),
                "zones": _bin_zones(tight_age_mask, include_bins=True),
            },
        },
    }


HSU2019_URL = "https://arxiv.org/e-print/1902.01417"


def _parse_hsu_cell(val_str: str) -> tuple[float, float, float, bool]:
    """Return (rate, err_hi, err_lo, is_upper_limit) from Hsu+2019 LaTeX table cell."""
    if val_str.startswith("<"):
        rate = float(re.sub(r"\\times10\^\{([^}]+)\}", r"e\1", val_str[1:]))
        return rate, 0.0, 0.0, True
    m_exp = re.search(r"\\times10\^\{([^}]+)\}", val_str)
    scale = 10.0 ** float(m_exp.group(1)) if m_exp else 1.0
    m_err = re.search(r"\^\{([^}]+)\}_\{([^}]+)\}", val_str)
    err_hi = abs(float(m_err.group(1))) * scale if m_err else 0.0
    err_lo = abs(float(m_err.group(2))) * scale if m_err else 0.0
    val_clean = re.sub(r"\^\{[^}]+\}_\{[^}]+\}", "", val_str)
    rate = float(re.sub(r"\\times10\^\{([^}]+)\}", r"e\1", val_clean))
    return rate, err_hi, err_lo, False


def parse_hsu2019_fgk(tar_path: str) -> dict:
    """Parse Hsu et al. (2019, AJ 158, 109) Table 1 (all FGK) and Table 3 (Type F/G/K split)."""
    with tarfile.open(tar_path, mode="r:gz") as tf:
        tex = tf.extractfile("DR25_Rates_Paper_Rev3_Clean.tex").read().decode("utf-8", "ignore")

    def _extract_table(label: str, min_cols: int, col_indices: list[int]) -> dict[int, list[tuple]]:
        label_pos = tex.find(f"\\label{{{label}}}")
        if label_pos == -1:
            raise RuntimeError(f"Could not locate Hsu+2019 {label} in LaTeX source")
        t_start = tex.rfind(r"\begin{deluxetable", 0, label_pos)
        t_end = tex.find(r"\end{deluxetable", label_pos)
        if t_start == -1 or t_end == -1:
            raise RuntimeError(f"Could not isolate Hsu+2019 {label} table bounds")
        parsed: dict[int, list[tuple]] = {ci: [] for ci in col_indices}
        range_re = re.compile(r"^\d+(?:\.\d+)?-\d+(?:\.\d+)?$")
        for line in tex[t_start:t_end].splitlines():
            clean = re.sub(r"\\phn\s*", "", line).replace("$", "").strip()
            if "&" not in clean or not clean[0].isdigit():
                continue
            parts = [p.strip().rstrip("\\") for p in clean.split("&")]
            if len(parts) < min_cols or not range_re.match(parts[0]) or not range_re.match(parts[1]):
                continue
            plo, phi = map(float, parts[0].split("-"))
            rlo, rhi = map(float, parts[1].split("-"))
            for ci in col_indices:
                rate, ehi, elo, is_ul = _parse_hsu_cell(parts[ci])
                parsed[ci].append((plo, phi, rlo, rhi, rate, ehi, elo, is_ul))
        return parsed

    rows = _extract_table("tab:occ_rates", 3, [2])[2]
    exopag_cols = _extract_table("tab:exopag_occ_rates", 5, [2, 3, 4])

    earth_dv = 11186.0 / math.sqrt(2.0) + 1500.0
    earth_pay3 = _stage_payload(earth_dv, 3)

    def _cell_fractions(
        rlo: float,
        rhi: float,
        pure_rocky: bool,
        smooth_blend: bool = False,
        sigma_log10m: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Return (f_ssto_imp, f_below_earth_pay3, f_below_3pct_pay3, f_two_sided_rocky_ssto_ok)."""
        rs = np.linspace(rlo, rhi, 25)
        m_rock = 0.90 * (rs ** 3.45)
        m_vol = 1.74 * (rs ** 1.58)
        if sigma_log10m > 0.0:
            # 7-point Gauss-Hermite quadrature for intrinsic planet-to-planet scatter
            gh_x, gh_w = np.polynomial.hermite.hermgauss(7)
            gh_w_norm = gh_w / math.sqrt(math.pi)
            base_m = np.where(pure_rocky | (rs <= 1.6), m_rock, m_vol)
            f_ssto_acc, f_e3_acc, f_3p_acc, f_gold_acc = 0.0, 0.0, 0.0, 0.0
            rocky_mask = (rs <= 1.6) if not pure_rocky else np.ones_like(rs, dtype=bool)
            for x_k, w_k in zip(gh_x, gh_w_norm):
                m_k = base_m * (10.0 ** (math.sqrt(2.0) * sigma_log10m * float(x_k)))
                dvs_k = (11186.0 * np.sqrt(m_k / rs)) / math.sqrt(2.0) + 1500.0 * np.sqrt(m_k / (rs ** 2))
                p1_k = np.array([_stage_payload(float(dv), 1) for dv in dvs_k])
                p3_k = np.array([_stage_payload(float(dv), 3) for dv in dvs_k])
                f_ssto_acc += float(w_k) * float(np.mean(p1_k == 0.0))
                f_e3_acc += float(w_k) * float(np.mean(p3_k < earth_pay3))
                f_3p_acc += float(w_k) * float(np.mean(p3_k < 0.03))
                f_gold_acc += float(w_k) * float(np.mean(rocky_mask & (rs >= 0.80) & (m_k >= 0.50) & (p1_k > 0.0)))
            return f_ssto_acc, f_e3_acc, f_3p_acc, f_gold_acc
        if smooth_blend and not pure_rocky:
            # Smooth compositional mixture across Rogers (2015) / Fulton+2017 transition 1.4-1.8 R_E
            w_rock = np.clip((1.8 - rs) / 0.4, 0.0, 1.0)
            dv_r = (11186.0 * np.sqrt(m_rock / rs)) / math.sqrt(2.0) + 1500.0 * np.sqrt(m_rock / (rs ** 2))
            dv_v = (11186.0 * np.sqrt(m_vol / rs)) / math.sqrt(2.0) + 1500.0 * np.sqrt(m_vol / (rs ** 2))
            p1_r = np.array([_stage_payload(float(dv), 1) for dv in dv_r])
            p1_v = np.array([_stage_payload(float(dv), 1) for dv in dv_v])
            p3_r = np.array([_stage_payload(float(dv), 3) for dv in dv_r])
            p3_v = np.array([_stage_payload(float(dv), 3) for dv in dv_v])
            f_ssto = float(np.mean(w_rock * (p1_r == 0.0) + (1.0 - w_rock) * (p1_v == 0.0)))
            f_e3 = float(np.mean(w_rock * (p3_r < earth_pay3) + (1.0 - w_rock) * (p3_v < earth_pay3)))
            f_3p = float(np.mean(w_rock * (p3_r < 0.03) + (1.0 - w_rock) * (p3_v < 0.03)))
            f_gold = float(np.mean(w_rock * ((rs >= 0.80) & (m_rock >= 0.50) & (p1_r > 0.0))))
            return f_ssto, f_e3, f_3p, f_gold

        masses = np.where(pure_rocky | (rs <= 1.6), m_rock, m_vol)
        dvs = (11186.0 * np.sqrt(masses / rs)) / math.sqrt(2.0) + 1500.0 * np.sqrt(masses / (rs ** 2))
        p1s = np.array([_stage_payload(float(dv), 1) for dv in dvs])
        p3s = np.array([_stage_payload(float(dv), 3) for dv in dvs])
        rocky_mask = (rs <= 1.6) if not pure_rocky else np.ones_like(rs, dtype=bool)
        gold_mask = rocky_mask & (rs >= 0.80) & (masses >= 0.50) & (p1s > 0.0)
        return float(np.mean(p1s == 0.0)), float(np.mean(p3s < earth_pay3)), float(np.mean(p3s < 0.03)), float(np.mean(gold_mask))

    def _eval_window(row_list: list[tuple], plo_min: float, phi_max: float, rmin: float, rmax: float, pure_rocky: bool) -> dict:
        sub = [x for x in row_list if x[0] >= plo_min and x[1] <= phi_max and x[2] >= rmin and x[3] <= rmax]
        tot_rate = sum(0.0 if x[7] else x[4] for x in sub)
        w_ssto, w_ssto_smooth, w_ssto_scat, w_e3, w_3p, w_gold = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for _, _, rlo, rhi, rate, _, _, is_ul in sub:
            if is_ul or rate <= 0.0:
                continue
            f_ssto, f_e3, f_3p, f_gold = _cell_fractions(rlo, rhi, pure_rocky, smooth_blend=False, sigma_log10m=0.0)
            f_ssto_sm, _, _, _ = _cell_fractions(rlo, rhi, pure_rocky, smooth_blend=True, sigma_log10m=0.0)
            f_ssto_sc, _, _, _ = _cell_fractions(rlo, rhi, pure_rocky, smooth_blend=False, sigma_log10m=0.25)
            w_ssto += rate * f_ssto
            w_ssto_smooth += rate * f_ssto_sm
            w_ssto_scat += rate * f_ssto_sc
            w_e3 += rate * f_e3
            w_3p += rate * f_3p
            w_gold += rate * f_gold
        return {
            "occ_per_fgk_star": round(tot_rate, 4),
            "frac_ssto_impossible": round(w_ssto / tot_rate, 4) if tot_rate > 0 else 0.0,
            "frac_ssto_impossible_smooth_blend": round(w_ssto_smooth / tot_rate, 4) if tot_rate > 0 else 0.0,
            "frac_ssto_impossible_scatter_0p25dex": round(w_ssto_scat / tot_rate, 4) if tot_rate > 0 else 0.0,
            "frac_below_earth_pay3": round(w_e3 / tot_rate, 4) if tot_rate > 0 else 0.0,
            "frac_below_3pct_pay3": round(w_3p / tot_rate, 4) if tot_rate > 0 else 0.0,
            "frac_two_sided_rocky_ssto_goldilocks": round(w_gold / tot_rate, 4) if tot_rate > 0 else 0.0,
        }

    def _exact_ratio_extrema(terms: list[tuple[float, float, float]]) -> list[float]:
        """Exact min and max of sum(f_j r_j) / sum(r_j) for intervals r_j in [lo_j, hi_j]."""
        def _solve(maximize: bool) -> float:
            r = [0.5 * (lo + hi) for lo, hi, _ in terms]
            for _ in range(32):
                num = sum(f * ri for ri, (_, _, f) in zip(r, terms))
                den = sum(r)
                lam = (num / den) if den > 0.0 else 0.0
                new_r = [
                    hi if ((f > lam) if maximize else (f < lam)) else lo
                    for lo, hi, f in terms
                ]
                if new_r == r and den > 0.0:
                    return round(lam, 4)
                r = new_r
            num = sum(f * ri for ri, (_, _, f) in zip(r, terms))
            den = sum(r)
            return round((num / den) if den > 0.0 else 0.0, 4)

        return [_solve(False), _solve(True)]

    def _eval_bracket(row_list: list[tuple], plo_min: float, phi_max: float, rmin: float, rmax: float, pure_rocky: bool) -> dict:
        """Exact minimax [min, max] over both upper limits [0, UL_j] and ABC rate uncertainties [r-elo, r+ehi]."""
        sub = [x for x in row_list if x[0] >= plo_min and x[1] <= phi_max and x[2] >= rmin and x[3] <= rmax]
        det_rate, ul_rate = 0.0, 0.0
        w_ssto_det, w_e3_det = 0.0, 0.0
        n_ul = 0
        ul_only_ssto_terms, ul_only_e3_terms = [], []
        full_unc_ssto_terms, full_unc_e3_terms = [], []
        for _, _, rlo, rhi, rate, ehi, elo, is_ul in sub:
            f_ssto, f_e3, _, _ = _cell_fractions(rlo, rhi, pure_rocky, smooth_blend=False)
            if is_ul:
                n_ul += 1
                ul_rate += rate
                ul_only_ssto_terms.append((0.0, rate, f_ssto))
                ul_only_e3_terms.append((0.0, rate, f_e3))
                full_unc_ssto_terms.append((0.0, rate, f_ssto))
                full_unc_e3_terms.append((0.0, rate, f_e3))
            else:
                det_rate += rate
                w_ssto_det += rate * f_ssto
                w_e3_det += rate * f_e3
                r_min = max(0.0, rate - elo)
                r_max = rate + ehi
                ul_only_ssto_terms.append((rate, rate, f_ssto))
                ul_only_e3_terms.append((rate, rate, f_e3))
                full_unc_ssto_terms.append((r_min, r_max, f_ssto))
                full_unc_e3_terms.append((r_min, r_max, f_e3))
        ssto_det_only = (w_ssto_det / det_rate) if det_rate > 0 else None
        e3_det_only = (w_e3_det / det_rate) if det_rate > 0 else None
        return {
            "n_cells": len(sub),
            "n_upper_limit_cells": n_ul,
            "occ_detected_only": round(det_rate, 4),
            "occ_with_ul_ceiling": round(det_rate + ul_rate, 4),
            "frac_ssto_det_only": round(ssto_det_only, 4) if ssto_det_only is not None else None,
            "frac_ssto_bracket": _exact_ratio_extrema(ul_only_ssto_terms),
            "frac_ssto_abc_full_bracket": _exact_ratio_extrema(full_unc_ssto_terms),
            "frac_below_earth_pay3_det_only": round(e3_det_only, 4) if e3_det_only is not None else None,
            "frac_below_earth_pay3_bracket": _exact_ratio_extrema(ul_only_e3_terms),
            "frac_below_earth_pay3_abc_full_bracket": _exact_ratio_extrema(full_unc_e3_terms),
        }

    spectral_out = {}
    insol_hz_periods = {"type_f": (320.0, 640.0), "type_g": (160.0, 640.0), "type_k": (80.0, 320.0)}
    for sp_name, col_idx in [("type_f", 2), ("type_g", 3), ("type_k", 4)]:
        sp_rows = exopag_cols[col_idx]
        hz_p0, hz_p1 = insol_hz_periods[sp_name]
        spectral_out[sp_name] = {
            "p_10_80d_small_0p67_2p25": _eval_bracket(sp_rows, 10.0, 80.0, 0.67, 2.25, False),
            "p_10_320d_small_0p67_2p25": _eval_bracket(sp_rows, 10.0, 320.0, 0.67, 2.25, False),
            "p_10_320d_rocky_0p67_1p50": _eval_bracket(sp_rows, 10.0, 320.0, 0.67, 1.50, True),
            "p_80_320d_hz_small_0p67_2p25": _eval_bracket(sp_rows, 80.0, 320.0, 0.67, 2.25, False),
            "insol_matched_hz_small_0p67_2p25": {
                "period_range_d": [hz_p0, hz_p1],
                **_eval_bracket(sp_rows, hz_p0, hz_p1, 0.67, 2.25, False),
            },
        }

    return {
        "source": "Hsu et al. (2019), AJ 158, 109, Table 1 (Combined Detection & Vetting Efficiency, FGK hosts) & Table 3 (Type F/G/K ExoPAG grid)",
        "url": HSU2019_URL,
        "raw_tar_sha256": sha256_file(tar_path),
        "regimes": {
            "fgk_1_16d_small_0p5_2p5": _eval_window(rows, 1.0, 16.0, 0.50, 2.50, False),
            "fgk_1_16d_rocky_0p5_1p5": _eval_window(rows, 1.0, 16.0, 0.50, 1.50, True),
            "fgk_0p5_64d_small_0p75_2p5": _eval_window(rows, 0.5, 64.0, 0.75, 2.50, False),
            "fgk_0p5_64d_rocky_0p75_1p5": _eval_window(rows, 0.5, 64.0, 0.75, 1.50, True),
        },
        "upper_limit_brackets": {
            "fgk_0p5_256d_small_0p75_2p5": _eval_bracket(rows, 0.5, 256.0, 0.75, 2.50, False),
            "fgk_64_256d_small_0p75_2p5": _eval_bracket(rows, 64.0, 256.0, 0.75, 2.50, False),
            "fgk_64_256d_rocky_0p75_1p5": _eval_bracket(rows, 64.0, 256.0, 0.75, 1.50, True),
        },
        "exopag_spectral_types": spectral_out,
    }


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(repo_root, "data")
    os.makedirs(data_dir, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Directory holding raw downloaded catalog files")
    ap.add_argument("--download", action="store_true", help="Download missing catalogs from VizieR / NASA IPAC / SDSS / arXiv")
    ap.add_argument("--only-exoplanets", action="store_true", help="Process only NASA Exoplanet Archive CSV")
    ap.add_argument("--only-kepler-radial", action="store_true", help="Process Kepler DR25 KOIs and APOGEE astroNN radial FITS")
    ap.add_argument("--only-hsu", action="store_true", help="Process only Hsu+2019 FGK occurrence table")
    args = ap.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)

    run_stellar = not (args.only_exoplanets or args.only_kepler_radial or args.only_hsu)
    run_exo = args.only_exoplanets or run_stellar
    run_kr = args.only_kepler_radial or run_stellar
    run_hsu = args.only_hsu or run_stellar

    if run_stellar:
        apogee_tsv = os.path.join(args.raw_dir, "apogee17_starhorse_ages.tsv")
        gcs_tsv = os.path.join(args.raw_dir, "casagrande2011_gcs.tsv")
        if args.download:
            if not os.path.exists(apogee_tsv):
                download(VIZIER_APOGEE_URL, apogee_tsv)
            if not os.path.exists(gcs_tsv):
                download(VIZIER_GCS_URL, gcs_tsv)
        apogee_out = parse_apogee_starhorse(apogee_tsv)
        gcs_out = parse_casagrande_gcs(gcs_tsv)
        with open(os.path.join(data_dir, "apogee_gaia_age_metallicity.json"), "w", encoding="utf-8") as f:
            json.dump(apogee_out, f, indent=2)
        with open(os.path.join(data_dir, "casagrande2011_gcs_age_metallicity.json"), "w", encoding="utf-8") as f:
            json.dump(gcs_out, f, indent=2)
        print(f"Wrote APOGEE+Gaia (N_solar={apogee_out['n_solar_annulus']}) and GCS (N={gcs_out['n_valid']})")

    if run_exo:
        exo_csv = os.path.join(args.raw_dir, "nasa_exoplanets_mr_clean.csv")
        if args.download and not os.path.exists(exo_csv):
            download(NASA_TAP_URL, exo_csv)
        exo_out = parse_nasa_exoplanets(exo_csv)
        with open(os.path.join(data_dir, "nasa_exoplanets_launch_stats.json"), "w", encoding="utf-8") as f:
            json.dump(exo_out, f, indent=2)
        print(
            f"Wrote NASA Exoplanets (N_clean={exo_out['n_clean_total']}, "
            f"N_small={exo_out['subsets']['small_r_le_2p5']['n']}, "
            f"N_rocky={exo_out['subsets']['rocky_r_le_1p6']['n']}, "
            f"N_temp={exo_out['subsets']['temperate_small_r_le_2p5']['n']})"
        )

    if run_kr:
        kep_csv = os.path.join(args.raw_dir, "kepler_dr25_kois.csv")
        astronn_fits = os.path.join(args.raw_dir, "apogee_astroNN-DR17.fits")
        if args.download:
            if not os.path.exists(kep_csv):
                download(KEPLER_DR25_URL, kep_csv)
            if not os.path.exists(astronn_fits):
                download(ASTRONN_DR17_URL, astronn_fits)
        kep_out = parse_kepler_dr25(kep_csv)
        with open(os.path.join(data_dir, "kepler_dr25_launch_stats.json"), "w", encoding="utf-8") as f:
            json.dump(kep_out, f, indent=2)
        rad_out = parse_apogee_astronn_radial(astronn_fits)
        with open(os.path.join(data_dir, "apogee_dr17_astronn_radial.json"), "w", encoding="utf-8") as f:
            json.dump(rad_out, f, indent=2)
        print(
            f"Wrote Kepler DR25 (N_p100={kep_out['period_cuts']['p_le_100d']['small_r_le_2p5_bimodal']['n']}) "
            f"and APOGEE astroNN Radial (N={rad_out['n_clean_total']}, {len(rad_out['radial_zones'])} zones)"
        )
    if run_hsu:
        hsu_tar = os.path.join(args.raw_dir, "hsu2019_1902_01417.tar.gz")
        if args.download and not os.path.exists(hsu_tar):
            download(HSU2019_URL, hsu_tar)
        hsu_out = parse_hsu2019_fgk(hsu_tar)
        with open(os.path.join(data_dir, "hsu2019_fgk_launch_stats.json"), "w", encoding="utf-8") as f:
            json.dump(hsu_out, f, indent=2)
        print(
            f"Wrote Hsu+2019 FGK Completeness (0.75-2.5<=64d SSTO_imp="
            f"{hsu_out['regimes']['fgk_0p5_64d_small_0p75_2p5']['frac_ssto_impossible']*100:.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
