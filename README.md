# The Cosmic Spring: Empirical Age–Metallicity Test of Fermi-Paradox Chronology

Standalone astrophysics/astrobiology repository evaluating the **Cosmic Spring** Fermi-paradox hypothesis against real Milky Way age–metallicity survey catalogs and multi-stage orbital launch physics.

## Empirical Data Sources (VizieR)

* **APOGEE DR17 + Gaia EDR3 StarHorse** (`Queiroz et al. 2023`, A&A 673, A155, VizieR `J/A+A/673/A155/apogee17`): $N = 59{,}155$ clean solar-annulus MSTO/SGB stars ($6.5 \le R_{\mathrm{Gal}} \le 9.5\text{ kpc}$, $|Z_{\mathrm{Gal}}| \le 1.5\text{ kpc}$).
* **Geneva–Copenhagen Survey** (`Casagrande et al. 2011`, A&A 530, A138, VizieR `J/A+A/530/A138/catalog`): $N = 13{,}919$ nearby FGK stars.

Compact binned distributions with raw TSV SHA-256 checksums are stored in `data/`. To re-download and re-bin directly from VizieR:

```sh
python3 -I -B scripts/fetch_and_bin_data.py --raw-dir /tmp/cosmic_spring_raw --download
```

## Key Empirical Findings

* **Rapid early solar-annulus enrichment:** Both APOGEE+Gaia ($93.2\%$ at $t_b \in [2,3)\text{ Gyr}$) and GCS ($81.5\%$) show the solar annulus crossed $Z_{\mathrm{crit}} = 0.38\,Z_\odot$ within the first $2\text{--}3\text{ Gyr}$, **falsifying** a metallicity-driven ``sterile first $8\text{ Gyr}$'' cutoff.
* **Moderate LGRB suppression:** Calibrated to Piran & Jimenez (2014) ($50\%$ survival over the past $5\text{ Gyr}$), empirical $Z_{50}(t)$ yields a Cosmic Noon LGRB hazard ratio of $18.0\times$ today ($12.2\times$ in GCS), lowering early $4\text{-Gyr}$ survival ($t_b = 2 \to 6\text{ Gyr}$) to $0.096$ vs.\ $0.558$ for Earth.
* **SFH sensitivity:** Under Madau–Dickinson cosmic SFH, emergence peaks at $9.83\text{ Gyr}$ ($57.4\%$ of $0\text{--}25\text{ Gyr}$ cumulative emergence already occurred). Under a slower-declining Milky Way disk SFH ($\tau_{\mathrm{dep}} = 15\text{ Gyr}$), cumulative emergence today is $29.1\%$ with a future peak at $17.27\text{ Gyr}$.
* **Multi-stage Rocket Trap:** SSTO to LEO cuts off at $11.14\text{ km/s}$ ($I_{\mathrm{sp}} = 450\text{ s}, \epsilon_s = 0.08$); 3-stage chemical payload drops from $8.93\%$ ($11:1$ GLOW/payload) on Earth to $2.88\%$ ($35:1$) on KOI-87.

## Run Checks & Build Paper

```sh
python3 -I -B tests/check_cosmic_spring.py
python3 -I -B scripts/reproduce_paper.py
./build.sh
```

## License

MIT — see `LICENSE`.
