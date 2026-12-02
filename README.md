# The Cosmic Spring: Empirical Galactic Chrono-Chemistry, Exoplanet Launch Penalties & Detectability Windows

Reproducible research code, real-data catalogs, verification tests, and LaTeX manuscript examining why complex, detectable technological civilizations appear tightly bounded in cosmic time, planetary parameter space, and radiating lifespan.

## Key Empirical Inputs & Literature Anchors

1. **Solar-Annulus Chrono-Chemistry (`Queiroz et al. 2023`, `Casagrande et al. 2011`):**
   - **APOGEE DR17 + Gaia EDR3 StarHorse** (`N = 59,155` solar annulus stars) and **Geneva–Copenhagen Survey** (`N = 13,919` valid stars) refute a naive pre-8 Gyr metallicity sterility cutoff: `93.2%` and `81.5%` of stars formed at $t_b \in [2, 3)\text{ Gyr}$ already exceed $Z_{\mathrm{crit}} = 0.38\,Z_\odot$.
   - Coupled to Madau & Dickinson (2014) SFH and Piran & Jimenez (2014) / Spinelli et al. (2021) LGRB resetting (`18.0x` Noon/Today ratio for APOGEE+Gaia; $4$-Gyr survival `0.096` at $t=2\to 6\text{ Gyr}$ vs `0.558` for Earth), cumulative $0\text{--}25\text{ Gyr}$ emergence reaches `57.4%` (`54.2%` GCS) today (`29.1%` under a slowly declining Milky Way disk SFH).
2. **NASA Exoplanet Archive Confirmed Launch Census (`Fulton+2017`, `Rogers 2015`, `Hippke 2019`):**
   - From `1,231` clean planets ($\ge 3\sigma$ $M,R$, no upper limits, $\rho \le 20\text{ g/cm}^3$ from `ps`, `default_flag=1`), `87.2%` of small planets ($R \le 2.5\,R_\oplus$, $N=243$) and `73.9%` of rocky planets ($R \le 1.6\,R_\oplus$, $N=92$) are chemical SSTO-impossible (`> 11.14 km/s`), while `95.5%` and `91.3%` suffer worse 3-stage LEO payload fractions than Earth (`8.93%`), subject to RV/transit detection bias.
   - All `11` confirmed temperate small exoplanets passing strict $3\sigma$ cuts (including `TRAPPIST-1 d–g`, `TOI-1452 b`, `LHS 1140 b`, `K2-18 b`, and `TOI-2093 c`) are evaluated explicitly.
3. **Combustion, Metallurgy & Culturally Rich Aquatic Worlds (`Belcher+2010`, `Balbi & Frank 2024`, `Lingam & Loeb 2019`):**
   - Atmospheric $\mathrm{O}_2 \gtrsim 16\text{--}18\%$ and dry land enable reducing charcoal metallurgy ($\mathrm{CuO}+\mathrm{CO}$), copper conductors, optical glass, semiconductors, and fission engineering. Aquatic/low-$\mathrm{O}_2$ worlds can develop rich cultural and artistic civilizations behind a hard metallurgical wall while remaining silent to SETI.
4. **Thin-Shell Detectability & Post-Metallurgical Risk Compression (`Grimaldi 2017`, `Grimaldi & Marcy 2018`, `Hanson 1998`, `Bostrom 2002`, `Ord 2020`):**
   - Inside the Milky Way ($\le 10^5\text{ yr}$ crossing time), thin-disk EM shell intersection scales linearly with active lifespan $L$ and horizon volume $V_{\mathrm{slab}}(R_{\mathrm{det}})$; above the industrial wall, fission arsenals, autonomous AI, and socio-economic coordination failures compress $L$.

## Reproduction

```bash
# 1. Verify APOGEE+Gaia, GCS, NASA Exoplanets, Rocket Trap & Grimaldi Shell checks (7/7)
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
