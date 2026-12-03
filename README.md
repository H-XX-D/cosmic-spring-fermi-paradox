# The Cosmic Spring: Empirical Galactic Chrono-Chemistry, Exoplanet Launch Penalties & Detectability Windows

Reproducible research code, real-data catalogs, verification tests, and LaTeX manuscript examining why complex, detectable technological civilizations appear tightly bounded in cosmic time, planetary parameter space, and radiating lifespan.

## Key Empirical Inputs & Literature Anchors

1. **Solar-Annulus & Full-Disk Galactic Chrono-Chemistry (`Queiroz et al. 2023`, `Casagrande et al. 2011`, `Abdurro'uf et al. 2022`, `Mackereth et al. 2019`):**
   - **APOGEE DR17 + Gaia EDR3 StarHorse** (`N = 59,155` solar annulus stars) and **Geneva–Copenhagen Survey** (`N = 13,919` valid stars) refute a naive pre-8 Gyr metallicity sterility cutoff: `93.2%` (`[M/H]`) and `81.5%` (`[Fe/H]`, rising to `93.8%` after Salaris `1993` `[\alpha/Fe]` harmonization across `13,790` stars) already exceed $Z_{\mathrm{crit}} = 0.38\,Z_\odot$ by $t_b \in [2, 3)\text{ Gyr}$.
   - Coupled to Madau & Dickinson (2014) SFH and Piran & Jimenez (2014) / Spinelli et al. (2021) LGRB resetting (`18.0x` Noon/Today ratio for APOGEE+Gaia; `21.8x` with log-normal Jensen scatter correction; $4$-Gyr survival `0.096` at $t=2\to 6\text{ Gyr}$ vs `0.558` for Earth), cumulative $0\text{--}25\text{ Gyr}$ emergence reaches `57.4%` (`54.2%` GCS; `55.2%` Jensen-corrected; `43.3%` under a consistent Milky Way disk SFH, shifting to `27.5%` under a `60 Gyr` horizon vs `52.0%` for MD14, or `76.5%` for a quieter `p_5Gyr = 0.90` disk).
   - **Full-Disk Radial Extension (`APOGEE DR17 astroNN`, `N = 266,288` red giants across `0–18 kpc`):** Inner-bulge stellar surface density (`7.90x` Solar at $2.83\text{ kpc}$) depresses $4$-Gyr survival to `0.136`, while far-outer-disk metallicity (`[Fe/H]_50 = -0.437` at $13.63\text{ kpc}$) drops $f(Z \ge 0.38)$ to `45.7%`, peaking annular emergence yield at $6.5\text{--}8.1\text{ kpc}$ (`Lineweaver et al. 2004`).
2. **NASA Exoplanet Archive & Geometric-Debiased Kepler DR25 Launch Census (`Fulton+2017`, `Rogers 2015`, `Hippke 2019`, `Otegi+2020`, `Hsu+2019`):**
   - From `1,231` clean confirmed `ps` planets ($\ge 3\sigma$ $M,R$, no upper limits, $\rho \le 20\text{ g/cm}^3$), `87.2%` of small planets ($R \le 2.5\,R_\oplus$, $N=243$) and `73.9%` of rocky planets ($R \le 1.6\,R_\oplus$, $N=92$) are chemical SSTO-impossible (`> 11.14 km/s`), while `95.5%` and `91.3%` trail Earth (`8.93%`).
   - Removing RV mass-selection bias using geometric-transit-weighted ($w = a/R_\star$) **Kepler DR25** (`N = 2,085` small, `N = 1,124` rocky) drops rocky SSTO-impossibility to `50.5%–53.7%` across $P \le 25\text{--}100\text{ d}$ (`69.2%–73.3%` trail Earth), while applying full pipeline+vetting completeness on FGK stars (**Hsu et al. 2019**, $P \le 64\text{ d}$) drops rocky ($0.75\text{--}1.50\,R_\oplus$) SSTO-impossibility to `26.0%` (`52.8%` across all $0.75\text{--}2.50\,R_\oplus$ worlds), cleanly separating Type II expansion (Branch A) from surface EM SETI (Branch B).
   - **Chabrier (2003) IMF Lifetimes & Two-Sided Planetary Window:** Weighting stars by main-sequence lifetimes $\tau_{\mathrm{MS}}(M_\star) = 10\,M_\star^{-2.5}\text{ Gyr}$ reproduces `Loeb et al. (2016)`'s late peak (`48.4 Gyr`, `11.4%` realized today) if M dwarfs stay habitable ($f_M=1$), whereas `Luger & Barnes (2015)` pre-MS M-dwarf sterilization ($f_M=0$) snaps the peak back to `23.6 Gyr` (`9.78 Gyr` on G/K clocks). Coupling `Zahnle & Catling (2017)` lower retention ($M \ge 0.5\,M_\oplus, R \ge 0.8\,R_\oplus$) to rocky/SSTO ceilings narrows NASA's `243` small planets to `19/243` (`7.8%`).
   - All `11` confirmed temperate small exoplanets passing strict $3\sigma$ cuts (including `TRAPPIST-1 d–g`, `TOI-1452 b`, `LHS 1140 b`, `K2-18 b`, and `TOI-2093 c`) are evaluated explicitly.
3. **Combustion, Multi-Front Metallurgy & Culturally Rich Aquatic Worlds (`Belcher+2010`, `Balbi & Frank 2024`, `Lingam & Loeb 2019`):**
   - Atmospheric $\mathrm{O}_2 \gtrsim 16\text{--}18\%$, dry land, continental hydrothermal ore concentration, fossil fuels, and silica glass/vacuum tubes enable industrial copper/steel, semiconductors, and fission engineering. Aquatic/low-$\mathrm{O}_2$ worlds can develop rich cultural and artistic civilizations behind a hard metallurgical wall while remaining silent to SETI.
4. **Biological Sensitivity, Thin-Shell Detectability & Non-Catastrophic Quiet Modes (`Grimaldi 2017`, `Grimaldi & Marcy 2018`, `Spiegel & Turner 2012`, `Kipping 2020`, `Enriquez+2017`, `Price+2020`, `Hanson 1998`, `Bostrom 2002`, `Ord 2020`):**
   - Sweeping biological clock priors ($\mu_{\mathrm{bio}} = 1.5\text{--}6.0\text{ Gyr}$ plus hard-step $n=1,3,5$) spans `15.7%–79.8%` cumulative today emergence.
   - Breakthrough Listen 95% bounds ($f_{95} < 0.23\%$ within $50\text{ pc}$, `Price+2020`), `Gaia` background-field limits ($N_\star = 1{,}513$ at $50\text{ pc}$ giving $1/N < 0.0660\%$ / $95\%$ $< 0.198\%$, $N_\star = 19{,}011$ MS at $1\text{ kpc}$, and $N_\star = 288{,}315$ at $10\text{ kpc}$ with ISS caveat, `Wlodarczyk-Sroka+2020`), extragalactic Type III limits (`Griffith+2015`, $N\approx 10^5$ galaxies, $f_{95,\mathrm{gal}}<0.0030\%$), and Grimaldi shell geometry (verified within `0.82x–1.15x` of an exponential thin-disk integral) yield $\dot{N}\mathbb{E}[L_{\mathrm{eff}}] < 300.6$ at $5\text{ kly}$ ($\mathrm{EIRP} \ge 1.9\times 10^{15}\text{ W}$) and $< 3.00$ across $50\text{ kly}$ ($\ge 1.9\times 10^{17}\text{ W}$), satisfied via catastrophic $L$ compression, resource plateaus, or Shannon spread-spectrum/optical drift ($\eta_{\mathrm{leak}} \to 0$).
5. **Open-Bounds, Hypothesis Synthesis & Audit Stress Tests (`check_cosmic_spring.py` check 14, `table_open_bounds.tex`, `fig8_open_bounds.pdf`):**
   - APOGEE $R_d \in [2.1, 3.1]\text{ kpc}$, thin-plane ($|Z|\le 0.5\text{ kpc}$), tight-age ($\sigma_t \le 1.5\text{ Gyr}$), empirical inside-out SFH $n(t_b,R)$, and Salaris `[M/H]` (`MG_H`/`SI_H`) keep the annular peak in `6.5–8.1 kpc` (`17/18` combinations; inside-out drops outer-disk inflation `1.77x -> 0.59x`, `0.68x` Salaris). NASA $T_{\mathrm{eff}}$ separates FGK (`94.7%` SSTO-imp) from M dwarfs (`73.8%`), RV-biased `7.8%` Goldilocks rises to `36.4%` (`57.1%` rocky) under `Hsu+2019` completeness, `0.25-dex` intrinsic $M(R)$ scatter yields `31.8%` rocky / `46.7%` small (`<=64 d`), and insolation-matched HZs span `[20.0–100]%` (Type G, `160–640 d`) and `[8.4–91.9]%` (Type K, `80–320 d`). Across `25,000` coupled Drake–Grimaldi Monte Carlo draws, Breakthrough Listen's $C_{95}=3$ prunes `22.0%` of high-$\mathrm{O}_2$/long-lived isotropic priors while leaving `78.0%` consistent with silence.
6. **Competing-Risks Surviving Worlds, Geological/Impact, Superflare & Kessler Resets (`Section 5.4`, `competing_risks_surviving_worlds`, `table_surviving_worlds.tex`, `fig9_surviving_worlds.pdf`):**
   - Evaluates an $k=4$ Erlang sequential orbital-escape race ($T_{\mathrm{esc}} \in [150, 800]\text{ yr}$) against continuous-time nuclear/AI/biotech existential hazards (`Ord 2020` $1\%/13\%$ per century), empirical asteroid/volcanic resets (`VEI-8` `1/100 kyr` Mason+04 to `1/17 kyr` Rougier+18 + `1-km NEA` `1/600 kyr` Chapman & Morrison 1994 + `10-km / LIP` `21.4 Myr` mass extinctions `Courtillot & Renne 2003, Bond & Wignall 2014` -> $p_{\mathrm{nat},100} = 0.6\%$ Earth / `5.9%` active `10x` worlds), *Kepler* solar-type superflares (`Notsu+19`, `Okamoto+21` X700/X1000 `1/3,000–1/6,000 yr` -> `333–167` grid shocks/Myr; modeled cleanly as rebuild lag + conditional resource-stall), Kessler LEO cascades (`Kessler & Cour-Palais 1978`, restricted strictly to Branch A), and non-extinct resource-plateau arrest ($\tau_{\mathrm{res}} \in [150, 400]\text{ yr}$, `Energy Institute 2024` R/P context) across `C_95`-conditioned Galactic throughput. Pairing superflare + Kessler LEO lock drops Branch A escape to `4.7%` while holding `78.8%` alive on surfaces (`252k` 5-Gyr quiet worlds, `50.4` concurrent/Myr).
7. **Extended Physical Context, Close Binaries & Stoichiometry (`Section 6.2`, `physical_extension_bounds`, `additional_empirical_filters`):**
   - Constrains crustal ore/fossil industrial reboot capacity inside G/K HZ budgets ($\tau_{\mathrm{HZ}} = 6.00\text{ Gyr}$ at $1\,M_\odot$, $14.64\text{ Gyr}$ at $0.7\,M_\odot$) vs. renewable non-industrial cultural rebirths, evaluates exomoons (`0` confirmed in catalogs; nested giant-planet $\Delta v$ + radiation + retention floor), contrasts $0.9c$ energetics ($1.29\,c^2$ specific KE, $1.21\text{ GeV}$ ISM protons) against $0.01c$ intra-disk (`10.0 Myr`) vs. intergalactic (`>= 250 Myr`) voids, scales exact $C_{95}$-conditioned intrinsic active Milky Way medians (`0.463` per disk) over $\sim 10^{10}\text{--}10^{11}$ Milky-Way-equivalent galaxies (`Conselice+16` context) to $\sim 4.6\times 10^9\text{--}4.6\times 10^{10}$ isolated Earth-scale civilizations, quantifies `Raghavan+10`/`Kraus+16` close-binary suppression (`49.2%` [`41.6%–58.4%`] inside `47 +59/-23 AU` -> `85.7%` [`79.2%–90.5%`] system survival) and `Brewer & Fischer 2017` mantle stoichiometry (`C/O>1 <= 0.13%`, `~40% Mg/Si<1`), and notes `Laskar+93` Moon-obliquity stabilization as a debated climate factor.

## Reproduction

```bash
# 1. Verify all 16 checks (catalogs, BH, radial GHZ, open bounds, competing-risks, binaries, superflares)
python3 -I -B tests/check_cosmic_spring.py

# 2. Regenerate empirical tables and publication PDF figures
python3 -I -B scripts/reproduce_paper.py

# 3. Compile manuscript PDF
./build.sh
```

Optionally re-download and re-bin raw catalogs from VizieR & NASA Exoplanet Archive TAP into a temporary directory:

```bash
python3 -I -B scripts/fetch_and_bin_data.py --raw-dir "/Volumes/Mac Extra/AgentScratch"
```

## License

MIT License (see `LICENSE`).
