#!/usr/bin/env python3
"""Fetch and bin real Milky Way age-metallicity catalogs from VizieR.

Sources:
  1. Queiroz et al. (2023), A&A 673, A155 (VizieR J/A+A/673/A155/apogee17):
     StarHorse Bayesian ages, metallicities, and distances for APOGEE DR17 + Gaia EDR3.
  2. Casagrande et al. (2011), A&A 530, A138 (VizieR J/A+A/530/A138/catalog):
     Geneva-Copenhagen Survey (GCS) solar-neighborhood FGK stars.

Writes compact binned JSON tables under ``data/`` so the modeling and test suite
run deterministically offline while preserving full catalog provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

T_UNIVERSE_GYR = 13.80
R_SUN_KPC = 8.20


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "cosmic-spring-pipeline/1.0"})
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


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Directory containing or receiving raw VizieR TSV files")
    ap.add_argument("--download", action="store_true", help="Download TSV files from VizieR if missing")
    args = ap.parse_args()

    os.makedirs(args.raw_dir, exist_ok=True)
    apogee_tsv = os.path.join(args.raw_dir, "apogee17_starhorse_ages.tsv")
    gcs_tsv = os.path.join(args.raw_dir, "casagrande2011_gcs.tsv")

    if args.download:
        if not os.path.exists(apogee_tsv):
            print("Downloading Queiroz+2023 APOGEE DR17 + Gaia EDR3 StarHorse...")
            download(VIZIER_APOGEE_URL, apogee_tsv)
        if not os.path.exists(gcs_tsv):
            print("Downloading Casagrande+2011 GCS...")
            download(VIZIER_GCS_URL, gcs_tsv)

    data_dir = os.path.join(repo_root, "data")
    os.makedirs(data_dir, exist_ok=True)

    apogee_out = parse_apogee_starhorse(apogee_tsv)
    gcs_out = parse_casagrande_gcs(gcs_tsv)

    with open(os.path.join(data_dir, "apogee_gaia_age_metallicity.json"), "w", encoding="utf-8") as f:
        json.dump(apogee_out, f, indent=2)
    with open(os.path.join(data_dir, "casagrande2011_gcs_age_metallicity.json"), "w", encoding="utf-8") as f:
        json.dump(gcs_out, f, indent=2)

    print(f"Wrote APOGEE+Gaia bins (N_clean={apogee_out['n_clean_total']}, N_solar={apogee_out['n_solar_annulus']})")
    print(f"Wrote Casagrande+2011 GCS bins (N_valid={gcs_out['n_valid']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
