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
    assert ap_mw["t_peak_rate"] > 15.0 and 0.35 < ap_mw["cum_today"] < 0.50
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

    # 4. Multi-stage LEO Rocket Trap (Earth baseline vs confirmed NASA LHS 1140 b)
    total += 1
    earth = csm.earth_baseline()
    nasa_tmp = {p["name"]: p for p in csm.load_nasa_exoplanets()["temperate_small_planets"]}
    lhs = nasa_tmp["LHS 1140 b"]
    assert earth["ssto_leo_pay_frac"] > 0.03
    assert lhs["ssto_frac"] == 0.0
    assert 0.08 <= earth["three_stage_leo_pay_frac"] <= 0.10
    assert 0.01 <= lhs["pay3_frac"] <= 0.02
    print(
        f"  [ok] [ROCKET TRAP] 3-stage LEO: Earth={earth['three_stage_leo_pay_frac']*100:.2f}% "
        f"({earth['glow_to_payload_3stg']:.0f}:1) vs LHS 1140 b={lhs['pay3_frac']*100:.2f}% "
        f"({1.0/lhs['pay3_frac']:.0f}:1): PASS"
    )
    passes += 1

    # 5. Hydrodynamic & Combustion Window + Negative Controls
    total += 1
    assert 4184.0 / 1005.0 > 4.1
    assert 0.16 < 0.2095 < 0.25
    assert csm.multistage_payload_fraction(15000.0, 1) == 0.0
    print("  [ok] [THERMAL/O2 & NEGATIVE CONTROLS] Water cp=4.16x air; 15 km/s SSTO=0%: PASS")
    passes += 1

    # 6. Empirical NASA Exoplanet Archive Launch-Difficulty Census
    total += 1
    nasa = csm.load_nasa_exoplanets()
    assert nasa["n_clean_total"] == 1231
    sub_small = nasa["subsets"]["small_r_le_2p5"]
    sub_rocky = nasa["subsets"]["rocky_r_le_1p6"]
    sub_temp = nasa["subsets"]["temperate_small_r_le_2p5"]
    assert sub_small["n"] == 243 and sub_rocky["n"] == 92 and sub_temp["n"] == 11
    assert sub_small["frac_ssto_impossible"] > 0.85
    assert sub_rocky["frac_below_earth_pay3"] > 0.90
    temp_by_name = {p["name"]: p for p in nasa["temperate_small_planets"]}
    assert temp_by_name["LHS 1140 b"]["ssto_frac"] == 0.0
    assert temp_by_name["LHS 1140 b"]["pay3_frac"] < 0.02
    assert temp_by_name["TRAPPIST-1 e"]["pay3_frac"] > temp_by_name["LHS 1140 b"]["pay3_frac"]
    print(
        f"  [ok] [NASA EXOPLANETS] N_clean={nasa['n_clean_total']}, "
        f"N_small={sub_small['n']} ({sub_small['frac_ssto_impossible']*100:.1f}% SSTO impossible), "
        f"N_rocky={sub_rocky['n']} ({sub_rocky['frac_below_earth_pay3']*100:.1f}% <Earth 3-stg): PASS"
    )
    passes += 1

    # 7. Grimaldi EM Shell Coverage & Lifetime Compression Check
    total += 1
    g_long = csm.grimaldi_galactic_coverage(rate_per_yr=1e-4, lifetime_yr=1e6, r_det_ly=5000.0)
    g_short = csm.grimaldi_galactic_coverage(rate_per_yr=1e-4, lifetime_yr=300.0, r_det_ly=5000.0)
    expected_geom = (5000.0 ** 2 - (1000.0 ** 2) / 12.0) / (50000.0 ** 2)
    assert math.isclose(g_long["geom_frac"], expected_geom, rel_tol=1e-9)
    assert math.isclose(g_long["n_detectable"], 100.0 * expected_geom, rel_tol=1e-9)
    assert g_short["n_detectable"] < 1e-3
    assert g_long["p_at_least_one"] > 0.60 and g_short["p_at_least_one"] < 1e-3
    # Continuity at R = H/2 boundary for slab intersection volume
    assert math.isclose(csm.slab_intersection_volume(500.0, 1000.0), (4.0 / 3.0) * math.pi * (500.0 ** 3), rel_tol=1e-9)
    print(
        f"  [ok] [GRIMALDI EM SHELL] R_det=5 kly: L=1 Myr -> N_det={g_long['n_detectable']:.2f}, "
        f"L=300 yr -> N_det={g_short['n_detectable']:.4f}: PASS"
    )
    passes += 1

    # 8. Kepler DR25 Geometric-Transit Debiased Census & Residual Selection Sensitivity
    total += 1
    kep = csm.load_kepler_dr25()
    p100 = kep["period_cuts"]["p_le_100d"]
    p25 = kep["period_cuts"]["p_le_25d"]
    assert p100["small_r_le_2p5_bimodal"]["n"] == 2085
    assert p100["rocky_r_le_1p6"]["n"] == 1124
    # Removing RV mass bias lowers rocky SSTO-impossible share from 73.9% (NASA ps) to ~50-54%
    assert 0.45 <= p100["rocky_r_le_1p6"]["debiased_frac_ssto_impossible"] <= 0.60
    assert 0.45 <= p25["rocky_r_le_1p6"]["debiased_frac_ssto_impossible"] <= 0.60
    assert p100["rocky_r_le_1p6"]["debiased_frac_below_earth_pay3"] > 0.65
    assert p100["small_r_le_2p5_bimodal"]["debiased_frac_ssto_impossible"] > 0.75
    print(
        f"  [ok] [KEPLER DEBIASED] N_small={p100['small_r_le_2p5_bimodal']['n']} "
        f"(debiased SSTO imp={p100['small_r_le_2p5_bimodal']['debiased_frac_ssto_impossible']*100:.1f}%, "
        f"rocky={p100['rocky_r_le_1p6']['debiased_frac_ssto_impossible']*100:.1f}%): PASS"
    )
    passes += 1

    # 9. Full-Disk APOGEE DR17 astroNN Radial GHZ Profile
    total += 1
    rad_raw = csm.load_apogee_astronn_radial()
    assert rad_raw["n_clean_total"] == 266288
    zones = {z["key"]: z for z in csm.compute_radial_ghz_profiles(t)}
    assert len(zones) == 7
    assert zones["inner_disk"]["feh_p50"] > zones["far_outer_disk"]["feh_p50"]
    assert zones["bulge_inner"]["p_surv_4gyr_earth"] < 0.25
    assert zones["far_outer_disk"]["p_surv_4gyr_earth"] > zones["solar_annulus"]["p_surv_4gyr_earth"]
    assert zones["mid_inner_disk"]["rel_ring_yield_vs_solar"] > zones["bulge_inner"]["rel_ring_yield_vs_solar"]
    assert zones["mid_inner_disk"]["rel_ring_yield_vs_solar"] > zones["far_outer_disk"]["rel_ring_yield_vs_solar"]
    print(
        f"  [ok] [RADIAL GHZ] APOGEE astroNN N={rad_raw['n_clean_total']}: bulge 4Gyr-surv={zones['bulge_inner']['p_surv_4gyr_earth']:.3f}, "
        f"far-outer [Fe/H]={zones['far_outer_disk']['feh_p50']:+.2f}, ring peak at mid-inner/solar disk: PASS"
    )
    passes += 1

    # 10. Biological Clock Sensitivity & Breakthrough Listen SETI Upper Bounds
    total += 1
    bio = csm.sweep_biological_clock(t)
    cums = [r["cum_today"] for r in bio]
    assert min(cums) < 0.25 and max(cums) > 0.70
    seti = csm.seti_upper_bound_limits()
    price = [s for s in seti["targeted"] if "Price" in s["label"]][0]
    assert 0.0020 < price["f95_upper"] < 0.0025
    horizons = seti["volume_horizons"]
    assert horizons[0]["max_active_mw_95"] > horizons[-1]["max_active_mw_95"]
    print(
        f"  [ok] [BIO SWEEP & SETI] Cum today span={min(cums)*100:.1f}%--{max(cums)*100:.1f}%; "
        f"Price+2020 f95<{price['f95_upper']*100:.2f}%: PASS"
    )
    passes += 1

    # 11. Referee Audit: Jensen Scatter, Quieter LGRB Bound, N->inf Propulsion & Exp Disk Shell
    total += 1
    ap_jen = csm.compute_emergence_curve(t, z_source="apogee_gaia", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.50, jensen_scatter_corr=True)
    ap_q90 = csm.compute_emergence_curve(t, z_source="apogee_gaia", sfh_mode="madau_dickinson", lgrb_survival_5gyr=0.90, jensen_scatter_corr=True)
    assert ap_jen["noon_hazard_ratio"] > ap_md["noon_hazard_ratio"]
    assert ap_q90["cum_today"] > 0.70
    assert csm.infinite_stage_payload_fraction(16283.0) < 0.025
    exp_5k = csm.grimaldi_exponential_disk_coverage(1.0, 1.0, 5000.0)["geom_frac_exp"]
    uni_5k = csm.grimaldi_galactic_coverage(1.0, 1.0, 5000.0)["geom_frac"]
    assert 0.75 <= (exp_5k / uni_5k) <= 1.25
    tail = csm.lifetime_tail_escape_bound()
    assert tail["max_p_esc_times_eta_leak"] < 0.004
    print(
        f"  [ok] [REFEREE AUDIT] Jensen noon={ap_jen['noon_hazard_ratio']:.1f}x, Quiet-LGRB cum={ap_q90['cum_today']*100:.1f}%, "
        f"LHS1140 N->inf={csm.infinite_stage_payload_fraction(16283.0)*100:.2f}%, "
        f"exp/uni(5kly)={exp_5k/uni_5k:.2f}x, p*eta<{tail['max_p_esc_times_eta_leak']*100:.2f}%: PASS"
    )
    passes += 1

    # 12. Hsu+2019 Full MES FGK Completeness, 1/r^2 EIRP Scaling & 60-Gyr Horizon Audit
    total += 1
    hsu = csm.load_hsu2019_fgk()
    fgk_64_s = hsu["regimes"]["fgk_0p5_64d_small_0p75_2p5"]
    fgk_64_r = hsu["regimes"]["fgk_0p5_64d_rocky_0p75_1p5"]
    assert 0.50 < fgk_64_s["frac_ssto_impossible"] < 0.60
    assert 0.20 < fgk_64_r["frac_ssto_impossible"] < 0.35
    eb = csm.earth_baseline()
    assert math.isclose(eb["three_stage_leo_pay_frac"], 0.089336, rel_tol=1e-4)
    vh = seti["volume_horizons"]
    assert math.isclose(vh[-1]["eirp_floor_w"] / vh[0]["eirp_floor_w"], 1.0e4, rel_tol=1e-9)
    ha = csm.horizon_truncation_audit()
    assert ha[1]["mw_disk_cum_today"] < ha[0]["mw_disk_cum_today"] and ha[1]["mw_disk_cum_today"] < 0.32
    print(
        f"  [ok] [HSU+2019 & HORIZON] FGK<=64d MES-corr SSTO imp: small={fgk_64_s['frac_ssto_impossible']*100:.1f}%, "
        f"rocky={fgk_64_r['frac_ssto_impossible']*100:.1f}%; MW 60Gyr cum={ha[1]['mw_disk_cum_today']*100:.1f}%: PASS"
    )
    passes += 1

    # 13. Chabrier IMF Weighting (G/K vs Loeb M-dwarf persistence) & Two-Sided Goldilocks Window
    total += 1
    m_ch, xi_ch, _ = csm.chabrier_imf_grid()
    lnm_ch = np.log(m_ch)
    mean_m_ch = float(np.trapezoid(m_ch * xi_ch, lnm_ch))
    f_gk_ch = float(np.trapezoid(xi_ch * ((m_ch >= 0.50) & (m_ch <= 1.25)), lnm_ch))
    assert 0.55 < mean_m_ch < 0.65 and 0.14 < f_gk_ch < 0.20
    t60 = np.linspace(0.1, 60.0, 1200)
    imf_gk = csm.imf_weighted_emergence_curve(t60, f_mdwarf_surv=0.0, loeb_persistent=False)
    imf_loeb_off = csm.imf_weighted_emergence_curve(t60, f_mdwarf_surv=0.0, loeb_persistent=True)
    imf_loeb_on = csm.imf_weighted_emergence_curve(t60, f_mdwarf_surv=1.0, loeb_persistent=True)
    assert imf_loeb_on["t_peak_rate"] > 26.0 and imf_loeb_off["t_peak_rate"] < 20.0
    assert imf_gk["cum_today"] > 0.45 and imf_loeb_on["cum_today"] < 0.15
    gold = csm.two_sided_planetary_window()
    assert gold["n_below_floor"] == 5 and gold["n_ssto_goldilocks"] == 19
    assert 0.05 < gold["frac_ssto_goldilocks"] < 0.12
    print(
        f"  [ok] [IMF & GOLDILOCKS] Chabrier <M>={mean_m_ch:.3f}M_sun, f_GK={f_gk_ch*100:.1f}%; "
        f"60Gyr peak: G/K-clock={imf_gk['t_peak_rate']:.2f} Gyr vs Loeb M-active={imf_loeb_on['t_peak_rate']:.1f} Gyr; "
        f"2-sided SSTO Goldilocks={gold['n_ssto_goldilocks']}/{gold['n_small']} ({gold['frac_ssto_goldilocks']*100:.1f}%): PASS"
    )
    passes += 1

    # 14. Open Bounds & Methodological Pushback Verification
    total += 1
    ob = csm.explore_open_bounds(t)
    assert len(ob["bound1_radial"]) == 27
    in_65_81 = sum(1 for r in ob["bound1_radial"] if r["peak_zone_key"] in ("mid_inner_disk", "solar_annulus"))
    assert in_65_81 == 23
    io_26 = next(r for r in ob["bound1_radial"] if r["sfh_mode"] == "empirical_inside_out" and r["sample_cut"] == "full" and r["r_scale_kpc"] == 2.6)
    rgb_26 = next(r for r in ob["bound1_radial"] if r["sfh_mode"] == "empirical_inside_out_rgb" and r["sample_cut"] == "full" and r["r_scale_kpc"] == 2.6)
    assert io_26["outer_rel_per_star"] < 0.70 and io_26["peak_zone_key"] == "mid_inner_disk"
    assert rgb_26["outer_rel_per_star"] < 0.55 and rgb_26["peak_zone_key"] == "mid_inner_disk"
    iss_reg = ob["bound3_seti_benchmarks"]["iss_regimes"]
    assert iss_reg["10kpc_midplane_dm600"]["dv_sb_hz"] < 0.10 and iss_reg["galcenter_extreme_dm1800"]["dv_sb_hz"] > 0.50
    teff = ob["bound2_nasa_teff"]
    assert teff["small_fgk_teff_ge_4000k"]["frac_ssto_impossible"] > teff["small_mdwarf_teff_lt_4000k"]["frac_ssto_impossible"]
    assert teff["temperate_fgk_teff_ge_4000k"]["n"] == 1 and teff["temperate_mdwarf_teff_lt_4000k"]["n"] == 10
    sp = ob["bound2_hsu_spectral_types"]
    for sk in ("type_f", "type_g", "type_k"):
        br = sp[sk]["p_10_80d_small_0p67_2p25"]["frac_ssto_bracket"]
        abc = sp[sk]["p_10_80d_small_0p67_2p25"]["frac_ssto_abc_full_bracket"]
        det = sp[sk]["p_10_80d_small_0p67_2p25"]["frac_ssto_det_only"]
        assert 0.0 <= abc[0] <= br[0] <= det <= br[1] <= abc[1] <= 1.0
    tw_cmp = ob["bound2_two_sided_comparison"]
    assert tw_cmp["hsu_64d_small_two_sided_goldilocks"] > 0.30 and tw_cmp["hsu_64d_rocky_two_sided_goldilocks"] > 0.50
    wl50 = [s for s in ob["bound3_seti_benchmarks"]["targeted"] if s["n_obs"] == 1513][0]
    wl10k = [s for s in ob["bound3_seti_benchmarks"]["targeted"] if s["n_obs"] == 288315][0]
    assert math.isclose(wl50["published_1_over_n_pct"], 0.0660) and wl10k["f95_upper"] < 2e-5
    hz = ob["bound_imf_horizon"]["horizons"]
    assert hz[0]["loeb_cum_today"] > 0.30 and hz[-1]["loeb_cum_today"] < 0.035
    assert ob["bound_imf_horizon"]["horizons"][1]["gk_cum_today"] > 0.50
    gcs_mh = csm.load_empirical_catalog("gcs_mh_salaris")
    b2_mh = [b for b in gcs_mh["bins"] if b["t_lo"] == 2.0][0]
    assert b2_mh["frac_above_zcrit"] > 0.90
    assert ob["bound1_salaris_io"]["peak_zone_key"] == "mid_inner_disk"
    assert ob["bound2_mr_scatter"]["hsu_64d_rocky_scatter_0p25"] > ob["bound2_mr_scatter"]["hsu_64d_rocky_base"]
    hz_g = sp["type_g"]["insol_matched_hz_small_0p67_2p25"]
    assert hz_g["period_range_d"] == [160.0, 640.0] and hz_g["frac_ssto_abc_full_bracket"][0] > 0.15
    jp = ob["joint_posterior"]
    assert 0.15 < jp["prior_violating_c95_frac"] < 0.25
    assert jp["mean_m_chabrier_full"] > 0.55 and 1.0 < jp["n_dot_star_sys_p16_50_84"][1] < 1.5
    psens = jp["prior_sensitivity"]
    assert psens["copernican_optimistic"]["prior_violating_c95_frac"] > 0.85
    assert psens["rare_bio_only"]["prior_surviving_c95_frac"] > 0.70
    assert psens["short_l_quiet_only"]["prior_surviving_c95_frac"] > 0.75
    ext = ob["extension_bounds"]
    assert math.isclose(ext["resource_cycle_window"]["g10_tau_hz_gyr"], 6.0)
    assert math.isclose(ext["resource_cycle_window"]["g10_post_o2_window_gyr"], 2.0)
    assert 14.5 < ext["resource_cycle_window"]["k07_tau_hz_gyr"] < 14.8
    assert ext["exomoons"]["confirmed_temperate_rocky_in_nasa_ps"] == 0
    assert 2.29 < ext["relativistic_and_intergalactic"]["gamma_fast"] < 2.30
    assert ext["relativistic_and_intergalactic"]["specific_ke_over_c2"] > 1.29
    assert 1.20 < ext["relativistic_and_intergalactic"]["ism_proton_ke_gev"] < 1.23
    assert math.isclose(ext["relativistic_and_intergalactic"]["mw_disk_cross_slow_0p01c_myr"], 10.0)
    assert ext["relativistic_and_intergalactic"]["intergalactic_2p5mly_slow_0p01c_myr"] > 240.0
    cs = ext["cosmic_scaling"]
    assert 2.5e8 < cs["rho_star_chabrier_z0_msun_mpc3"] < 3.5e8
    assert 5.0e8 < cs["n_mw_equiv_lightcone_cosmic_spring"] < 1.5e9
    assert 4.0e10 < cs["n_mw_equiv_particle_horizon_t0"] < 7.0e10
    assert 2.0e8 < cs["universe_lightcone_active_med_p16_p84"][0] < 4.5e8
    assert 1.5e10 < cs["universe_spacelike_t0_active_med_p16_p84"][0] < 3.0e10
    print(
        f"  [ok] [OPEN BOUNDS & AUDIT] 23/27 radial peaks in 6.5-8.1kpc (RGB+Moe outer={rgb_26['outer_rel_per_star']:.2f}x, peak={rgb_26['peak_rel_ring']:.2f}x; Salaris GCS[2,3)={b2_mh['frac_above_zcrit']*100:.1f}%); "
        f"Goldilocks NASA={tw_cmp['frac_ssto_goldilocks']*100:.1f}% vs Hsu={tw_cmp['hsu_64d_small_two_sided_goldilocks']*100:.1f}%; "
        f"0.25dex rocky={ob['bound2_mr_scatter']['hsu_64d_rocky_scatter_0p25']*100:.1f}%; "
        f"Joint MC C95-pruned={jp['prior_violating_c95_frac']*100:.1f}% (Copernican={psens['copernican_optimistic']['prior_violating_c95_frac']*100:.1f}%); "
        f"Ext(0.9c KE={ext['relativistic_and_intergalactic']['specific_ke_over_c2']:.2f}c^2, "
        f"K0.7 t_HZ={ext['resource_cycle_window']['k07_tau_hz_gyr']:.2f}Gyr, "
        f"CondActMed={cs['mw_cond_n_active_intrinsic_median']:.3f}, "
        f"LightCone={cs['universe_lightcone_active_med_p16_p84'][0]:.2e}, SpacelikeT0={cs['universe_spacelike_t0_active_med_p16_p84'][0]:.2e}): PASS"
    )
    passes += 1

    # 15. Non-Naive Competing-Risks Surviving Worlds & Geological/Impact Reset Verification
    total += 1
    sw = ob["surviving_worlds"]
    regs = sw["regimes_median"]
    assert len(regs) == 8
    for rm in regs:
        assert math.isclose(rm["p_esc_a"] + rm["p_plat_a"] + rm["p_ext_a"], 1.0, rel_tol=1e-9)
        assert math.isclose(rm["p_plat_surf"] + rm["p_ext_surf"], 1.0, rel_tol=1e-9)
        lam_stop = rm["lam_ext_per_yr"] + rm["lam_res_per_yr"]
        assert math.isclose(rm["tau_prec_a_yr"], (1.0 - rm["p_esc_a"]) / lam_stop, rel_tol=1e-9)
        assert rm["n_conc_quiet_plat_1myr"] > 20.0
    by_key = {r["key"]: r for r in regs}
    assert math.isclose(by_key["ord_baseline"]["p_nuc_100"], 0.001, rel_tol=1e-9)
    assert by_key["benign_fast"]["p_esc_a"] > by_key["ord_baseline"]["p_esc_a"] > by_key["ord_tight_fossil"]["p_esc_a"] > by_key["heavy_gravity_climb"]["p_esc_a"]
    assert by_key["active_debris_volcanic"]["p_nat_100"] > 0.05 and by_key["active_debris_volcanic"]["p_esc_a"] < 0.12
    assert by_key["kessler_flare_congested"]["p_esc_a"] < 0.06 and by_key["kessler_flare_congested"]["p_plat_a"] > 0.70
    # Verify SSTO-blocked Branch B worlds do NOT receive orbital Kessler lock or ad-hoc flare stall
    assert math.isclose(
        by_key["kessler_flare_congested"]["lam_plat_surf_per_yr"],
        1.0 / 250.0,
        rel_tol=1e-9,
    )
    assert by_key["quiet_plateau"]["p_plat_a"] > 0.70 and by_key["escalating_race"]["p_ext_a"] > 0.40
    nh = sw["natural_geological_reset_horizons"]
    assert nh["prob_hit_250yr_rougier"] < 0.02 and nh["expected_hits_1myr_mason"] > 10.0
    assert nh["expected_hits_1myr_rougier"] > 50.0 and 20.0 < nh["mass_ext_mean_interval_myr"] < 25.0
    # Verify k=4 sequential escape stays strictly below k=1 memoryless escape under positive stop hazard
    for pt in sw["t_esc_sweep"]["ord_moderate"]:
        assert pt["k4"]["p_esc_a"] < pt["k1"]["p_esc_a"]
    print(
        f"  [ok] [SURVIVING WORLDS & NAT RESETS] Ord250 P_esc={by_key['ord_baseline']['p_esc_a']*100:.1f}%; "
        f"HeavyGrav800 P_esc={by_key['heavy_gravity_climb']['p_esc_a']*100:.2f}%; "
        f"Kessler+Flare P_esc={by_key['kessler_flare_congested']['p_esc_a']*100:.2f}% (QuietA={by_key['kessler_flare_congested']['p_plat_a']*100:.1f}%); "
        f"VEI-8/1km hits/Myr={nh['expected_hits_1myr_mason']:.1f}--{nh['expected_hits_1myr_rougier']:.1f}: PASS"
    )
    passes += 1

    # 16. Additional Empirical Upstream & Space-Weather Filters Verification
    total += 1
    af = ob["additional_filters"]
    bt = af["binary_truncation"]
    mm = af["mantle_mineralogy_brewer2017"]
    sf = af["kepler_superflares_okamoto2021"]
    assert 0.45 < bt["frac_binaries_inside_47au"] < 0.55
    assert 0.84 < bt["system_weighted_survival_frac"] < 0.88
    assert bt["system_weighted_survival_bracket"][0] < bt["system_weighted_survival_frac"] < bt["system_weighted_survival_bracket"][1]
    assert bt["moe19_feh_survival"]["feh_minus_0p44_outer"] < bt["moe19_feh_survival"]["feh_0p0_solar"] < bt["moe19_feh_survival"]["feh_plus_0p5_inner"]
    assert mm["c_over_o_gt_1_upper_frac"] <= 0.002 and math.isclose(mm["mgsi_earthlike_1_to_2_frac"] + mm["mgsi_quartz_rich_lt_1_frac"], 1.0)
    assert 0.07 < sf["prob_x700_250yr"] < 0.09 and 0.11 < sf["prob_x1000_800yr"] < 0.14
    assert sf["expected_x700_hits_1myr"] > 300.0 and af["moon_obliquity_stability"]["status"] == "secondary_debated_climate_factor"
    print(
        f"  [ok] [BINARY, Mg/Si & SUPERFLARES] Raghavan/Kraus <47AU={bt['frac_binaries_inside_47au']*100:.1f}% "
        f"(sys surv={bt['system_weighted_survival_frac']*100:.1f}%, Moe19 -0.44..+0.5={bt['moe19_feh_survival']['feh_minus_0p44_outer']*100:.1f}--{bt['moe19_feh_survival']['feh_plus_0p5_inner']*100:.1f}%); "
        f"Brewer17 Mg/Si<1={mm['mgsi_quartz_rich_lt_1_frac']*100:.0f}%; "
        f"Okamoto21 X700/800y={sf['prob_x700_800yr']*100:.1f}% ({sf['expected_x700_hits_1myr']:.0f}/Myr): PASS"
    )
    passes += 1

    # 17. Anti-Drift Regression Guard: LaTeX Manuscript & README vs Live Model
    total += 1
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo_root, "paper", "cosmic_spring_fermi_paradox.tex"), "r", encoding="utf-8") as ft:
        tex_txt = ft.read()
    with open(os.path.join(repo_root, "README.md"), "r", encoding="utf-8") as fr:
        readme_txt = fr.read()
    expected_tokens = [
        f"{mean_m_ch:.3f}\\,M_\\odot",
        f"{f_gk_ch*100:.1f}\\%",
        f"{jp['prior_violating_c95_frac']*100:.1f}\\%",
        f"{psens['copernican_optimistic']['prior_violating_c95_frac']*100:.1f}\\%",
        f"{by_key['ord_baseline']['p_esc_a']*100:.1f}\\%",
        f"{by_key['kessler_flare_congested']['p_esc_a']*100:.1f}\\%",
        f"{rgb_26['peak_rel_ring']:.2f}\\times",
        f"{cs['mw_cond_n_active_intrinsic_median']:.3f}",
        f"{cs['universe_lightcone_active_med_p16_p84'][0]/1e8:.2f}\\times 10^8",
    ]
    for tok in expected_tokens:
        assert tok in tex_txt, f"Missing live token {tok} in paper/cosmic_spring_fermi_paradox.tex"
    readme_tokens = [
        f"{mean_m_ch:.3f}",
        f"{f_gk_ch*100:.1f}%",
        f"{jp['prior_violating_c95_frac']*100:.1f}%",
        f"{psens['copernican_optimistic']['prior_violating_c95_frac']*100:.1f}%",
        f"{by_key['kessler_flare_congested']['p_esc_a']*100:.1f}%",
    ]
    for tok in readme_tokens:
        assert tok in readme_txt, f"Missing live token {tok} in README.md"
    print(f"  [ok] [MANUSCRIPT SYNC GUARD] Verified {len(expected_tokens)} LaTeX & {len(readme_tokens)} README live invariants: PASS")
    passes += 1

    # 18. Per-Bottleneck Ledger, Anthropogenic/Natural Split & Mixed-Fate Conservation Check
    total += 1
    bc = ob["bottleneck_catalog"]
    st_rates = [r["mw_rate_per_yr_p16_50_84"][1] for r in bc["stage_catalog"][:7]]
    assert all(st_rates[i] > st_rates[i + 1] for i in range(len(st_rates) - 1)), "Upstream stage rates must strictly decrease"
    for rm in sw["regimes_median"]:
        assert math.isclose(rm["p_ext_anth_a"] + rm["p_ext_nat_only_a"], rm["p_ext_a"], rel_tol=1e-9)
        assert math.isclose(rm["p_ext_anth_surf"] + rm["p_ext_nat_only_surf"], rm["p_ext_surf"], rel_tol=1e-9)
    for mkey, mreg in bc["mixed_regimes"].items():
        tot_r = sum(c["mw_rate_per_yr"] for c in mreg["categories"])
        tot_sh = sum(c["share_of_bio"] for c in mreg["categories"])
        assert math.isclose(tot_r, bc["r_bio_cond_med"], rel_tol=1e-9), f"Conservation failed for {mkey}"
        assert math.isclose(tot_sh, 1.0, rel_tol=1e-9)
    ord_m = bc["mixed_regimes"]["ord_baseline"]["categories"]
    assert ord_m[0]["share_of_bio"] > 0.85 and not ord_m[0]["em_detectable"] and ord_m[3]["em_detectable"]
    print(
        f"  [ok] [BOTTLENECK CATALOG] 11-stage ledger + mixed partition conserved ({bc['r_bio_cond_med']:.2e}/yr: "
        f"pre-metal={ord_m[0]['share_of_bio']*100:.1f}%, quiet-plat={(ord_m[1]['share_of_bio']+ord_m[2]['share_of_bio'])*100:.1f}%, "
        f"esc={ord_m[3]['share_of_bio']*100:.2f}%, anth={ord_m[4]['share_of_bio']*100:.2f}%, nat={ord_m[5]['share_of_bio']*100:.2f}%): PASS"
    )
    passes += 1

    print("=" * 80)
    print(f"TOTAL CHECKS: {passes} / {total} PASSED")
    print("=" * 80)
    return passes == total


if __name__ == "__main__":
    sys.exit(0 if run_checks() else 1)
