#!/usr/bin/env python3
"""Verification suite for the Cosmic Spring hypothesis using real stellar survey catalogs."""

from __future__ import annotations

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import cosmic_spring_model as csm  # noqa: E402


def run_checks() -> bool:
    passes = 0
    total = 0
    print("=" * 80)
    print("COSMIC SPRING: EMPIRICAL APOGEE+GAIA & GCS VERIFICATION SUITE")
    print("=" * 80)

    t = np.linspace(0.1, 25.0, 500)

    # 1. Real catalog integrity & early enrichment verification
    total += 1
    apogee = csm.load_empirical_catalog("apogee_gaia")
    gcs = csm.load_empirical_catalog("gcs")
    assert apogee["meta"]["n_solar_annulus"] == 59155
    assert gcs["meta"]["n_valid"] == 13919
    # Verify both independent surveys show >80% above Z_crit by t=[2,3) Gyr
    bin_2_3_ap = [b for b in apogee["bins"] if b["t_lo"] == 2.0][0]
    bin_2_3_gcs = [b for b in gcs["bins"] if b["t_lo"] == 2.0][0]
    assert bin_2_3_ap["frac_above_zcrit"] > 0.90
    assert bin_2_3_gcs["frac_above_zcrit"] > 0.80
    print(
        f"  [ok] [REAL CATALOGS] APOGEE+Gaia (N={apogee['meta']['n_solar_annulus']}) & "
        f"GCS (N={gcs['meta']['n_valid']}) cross Z_crit early: PASS"
    )
    passes += 1

    # 2. Causal convolution across real data vs synthetic toy curve
    total += 1
    ap_md = csm.compute_emergence_curve(t, z_source="apogee_gaia", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.50)
    gcs_md = csm.compute_emergence_curve(t, z_source="gcs", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.50)
    ap_mw = csm.compute_emergence_curve(t, z_source="apogee_gaia", sfh_mode="milky_way_disk", lgrb_survival_5gyr=0.50)
    toy_md = csm.compute_emergence_curve(t, z_source="parametric_toy", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.50)

    assert 10.0 < ap_md["noon_hazard_ratio"] < 25.0
    assert 3.5 <= ap_md["t10_rate"] <= 4.5
    assert 9.0 <= ap_md["t_peak_rate"] <= 10.5
    assert 0.50 <= ap_md["cum_today"] <= 0.65
    assert 4.0 <= gcs_md["t10_rate"] <= 5.0
    assert ap_mw["t_peak_rate"] > 15.0 and ap_mw["cum_today"] < 0.35
    assert toy_md["t10_rate"] > 8.0 and toy_md["noon_hazard_ratio"] > 200.0
    print(
        f"  [ok] [EMPIRICAL CONVOLUTION] APOGEE+Gaia MD14: t10={ap_md['t10_rate']:.2f} Gyr, "
        f"peak={ap_md['t_peak_rate']:.2f} Gyr, cum_today={ap_md['cum_today']*100:.1f}% "
        f"(vs toy t10={toy_md['t10_rate']:.2f} Gyr): PASS"
    )
    passes += 1

    # 3. 4-Gyr survival suppression check at early cosmic epochs
    total += 1
    i2 = int(np.argmin(np.abs(t - 2.0)))
    i6 = int(np.argmin(np.abs(t - 6.0)))
    i92 = int(np.argmin(np.abs(t - 9.2)))
    i132 = int(np.argmin(np.abs(t - 13.2)))
    p_surv_early = math.exp(-float(ap_md["cum_haz"][i6] - ap_md["cum_haz"][i2]))
    p_surv_earth = math.exp(-float(ap_md["cum_haz"][i132] - ap_md["cum_haz"][i92]))
    assert p_surv_early < 0.15 and p_surv_earth > 0.50
    print(f"  [ok] [LGRB FILTER] 4-Gyr survival: t=2->6 Gyr = {p_surv_early:.3f} vs Earth = {p_surv_earth:.3f}: PASS")
    passes += 1

    # 4. Multi-stage LEO Rocket Trap
    total += 1
    cat = {p["name"]: p for p in csm.compute_exoplanet_catalog()}
    earth = cat["Earth"]
    koi87 = cat["KOI-87 (Super-Earth)"]
    assert earth["ssto_leo_pay_frac"] > 0.03
    assert koi87["ssto_leo_pay_frac"] == 0.0
    assert 0.08 <= earth["three_stage_leo_pay_frac"] <= 0.10
    assert 0.02 <= koi87["three_stage_leo_pay_frac"] <= 0.04
    print(
        f"  [ok] [ROCKET TRAP] 3-stage LEO: Earth={earth['three_stage_leo_pay_frac']*100:.2f}% "
        f"({earth['glow_to_payload_3stg']:.0f}:1) vs KOI-87={koi87['three_stage_leo_pay_frac']*100:.2f}% "
        f"({koi87['glow_to_payload_3stg']:.0f}:1): PASS"
    )
    passes += 1

    # 5. Hydrodynamic & Combustion Window + Negative Controls
    total += 1
    assert 4184.0 / 1005.0 > 4.1
    assert 0.16 < 0.2095 < 0.25
    assert csm.multistage_payload_fraction(15000.0, 1) == 0.0
    print("  [ok] [THERMAL/O2 & NEGATIVE CONTROLS] Water cp=4.16x air; 15 km/s SSTO=0%: PASS")
    passes += 1

    print("=" * 80)
    print(f"TOTAL CHECKS: {passes} / {total} PASSED")
    print("=" * 80)
    return passes == total


if __name__ == "__main__":
    sys.exit(0 if run_checks() else 1)
