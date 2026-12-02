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
    "&-out=%5BFe/H%5D,ageMLP&-out.max=unlimited"
)

NASA_TAP_QUERY = (
    "select pl_name,hostname,pl_rade,pl_radeerr1,pl_radeerr2,"
    "pl_bmasse,pl_bmasseerr1,pl_bmasseerr2,pl_bmasselim,pl_bmassprov,"
    "pl_dens,pl_eqt,pl_insol,st_met,st_age,discoverymethod "
    "from ps where default_flag=1 and pl_rade is not null and pl_bmasse is not null "
    "and pl_rade > 0 and pl_bmasse > 0 and (pl_bmasselim = 0 or pl_bmasselim is null)"
)
NASA_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    + urllib.parse.urlencode({"query": NASA_TAP_QUERY, "format": "csv"})
)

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


def parse_casagrande_gcs(tsv_path: str) -> dict:
    tb_list, feh_list = [], []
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
                feh, age = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if 0.0 < age <= T_UNIVERSE_GYR:
                tb_list.append(T_UNIVERSE_GYR - age)
                feh_list.append(feh)

    tb_np = np.array(tb_list)
    feh_np = np.array(feh_list)
    return {
        "source": "Casagrande et al. (2011), A&A 530, A138, VizieR J/A+A/530/A138/catalog",
        "doi": "10.26093/cds/vizier.35300138",
        "url": VIZIER_GCS_URL,
        "raw_tsv_sha256": sha256_file(tsv_path),
        "raw_parsed_rows": total_rows,
        "quality_cuts": "0 < ageMLP <= 13.8 Gyr",
        "n_valid": int(len(tb_np)),
        "bins": compute_bins(tb_np, feh_np),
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

    return {
        "source": "NASA Exoplanet Archive Planetary Systems (ps, default_flag=1)",
        "url": NASA_TAP_URL,
        "raw_csv_sha256": sha256_file(csv_path),
        "raw_rows": raw_rows,
        "quality_cuts": "pl_bmasselim=0/null, mass>=3sigma, radius>=3sigma, rho<=20 g/cm^3",
        "n_clean_total": len(clean_all),
        "earth_baseline_3stg_pay_frac": round(earth_pay3, 6),
        "subsets": {
            "small_r_le_2p5": _subset_launch_summary(small, earth_pay3),
            "rocky_r_le_1p6": _subset_launch_summary(rocky_16, earth_pay3),
            "dense_rocky_r_le_2p0_rho_ge_3p5": _subset_launch_summary(dense_rocky, earth_pay3),
            "temperate_small_r_le_2p5": _subset_launch_summary(temperate_small, earth_pay3),
        },
        "small_planets": small,
        "temperate_small_planets": temperate_small,
    }


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(repo_root, "data")
    os.makedirs(data_dir, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Directory holding raw downloaded catalog files")
    ap.add_argument("--download", action="store_true", help="Download missing catalogs from VizieR / NASA IPAC")
    ap.add_argument("--only-exoplanets", action="store_true", help="Process only NASA Exoplanet Archive CSV")
    args = ap.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)

    if not args.only_exoplanets:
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
