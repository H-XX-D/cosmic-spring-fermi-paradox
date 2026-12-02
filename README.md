# The Cosmic Spring: Empirical Galactic Chrono-Chemistry, Exoplanet Launch Penalties & Detectability Windows

Reproducible research code, real-data catalogs, verification tests, and LaTeX manuscript examining why complex, detectable technological civilizations appear tightly bounded in cosmic time, planetary parameter space, and radiating lifespan.

## Key Empirical Inputs & Literature Anchors

1. **Solar-Annulus & Full-Disk Galactic Chrono-Chemistry (`Queiroz et al. 2023`, `Casagrande et al. 2011`, `Abdurro'uf et al. 2022`, `Mackereth et al. 2019`):**
   - **APOGEE DR17 + Gaia EDR3 StarHorse** (`N = 59,155` solar annulus stars) and **Geneva–Copenhagen Survey** (`N = 13,919` valid stars) refute a naive pre-8 Gyr metallicity sterility cutoff: `93.2%` and `81.5%` of stars formed at $t_b \in [2, 3)\text{ Gyr}$ already exceed $Z_{\mathrm{crit}} = 0.38\,Z_\odot$.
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
   - Breakthrough Listen 95% bounds ($f_{95} < 0.23\%$ within $50\text{ pc}$, `Price+2020`), `Gaia` background-field limits ($N=288{,}315$ stars, $f_{95} < 0.066\%$ at $50\text{ pc}$ and $<0.039\%$ at $200\text{ pc}$, `Wlodarczyk-Sroka+2020`), extragalactic Type III limits (`Griffith+2015`, $N\approx 10^5$ galaxies, $f_{95,\mathrm{gal}}<0.0030\%$), and Grimaldi shell geometry (verified within `0.82x–1.15x` of an exponential thin-disk integral) yield $\dot{N}\mathbb{E}[L_{\mathrm{eff}}] < 300.6$ at $5\text{ kly}$ ($\mathrm{EIRP} \ge 1.9\times 10^{15}\text{ W}$) and $< 3.00$ across $50\text{ kly}$ ($\ge 1.9\times 10^{17}\text{ W}$), satisfied via catastrophic $L$ compression, resource plateaus, or Shannon spread-spectrum/optical drift ($\eta_{\mathrm{leak}} \to 0$).
5. **Open-Bounds Stress Tests (`check_cosmic_spring.py` check 14, `table_open_bounds.tex`, `fig8_open_bounds.pdf`):**
   - APOGEE $R_d \in [2.1, 3.1]\text{ kpc}$ plus thin-plane ($|Z|\le 0.5\text{ kpc}$) and tight-age ($\sigma_t \le 1.5\text{ Gyr}$) cuts keep the annular peak in `6.5–8.1 kpc` (`9/9` combinations); NASA $T_{\mathrm{eff}}$ separates FGK (`94.7%` SSTO-imp) from M dwarfs (`73.8%`), while `Hsu+2019` Type G/K exact minimax $[0,\mathrm{UL}_j]$ brackets stay tight at `10–80 d` (`41.0–56.6%` G, `41.2–50.3%` K) and widen in `80–320 d` habitable zones (`11.1–100%` G, `13.7–81.4%` K); beaming/duty relaxation $f_{\mathrm{det}}=0.01$ loosens Gaia 288k ceilings to $<0.104\%$.

## Reproduction

```bash
# 1. Verify APOGEE+Gaia, GCS, NASA Exoplanets, Kepler DR25, Hsu+2019, Radial GHZ, Bio/SETI, IMF, Goldilocks & Open Bounds (14/14)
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
