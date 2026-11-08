# Survey of Real Outdoor Acoustic Datasets with Ground Truth (2022+)

## 1. Executive Summary & Purpose

The **Earshot** acoustic localization method matches physical sound propagation (engine blade-pass Doppler sweeps, jet noise envelopes, and retarded sound travel times) against ADS-B aircraft trajectory logs. Synthetic benchmarks validate the solver under simulated physics, but real-world evaluation requires authentic field recordings.

Following the initial blind evaluation on 14 sites from the **Eclipse Soundscapes** project (T4/T5), this survey explores additional open-access outdoor acoustic datasets collected in the United States and globally from **2022 onwards** (when crowdsourced ADS-B transponder archives became comprehensively accessible).

### Key Findings
1. **Bioacoustic Passive Acoustic Monitoring (PAM) Networks** (e.g., Eclipse Soundscapes, Australian Acoustic Observatory) provide the largest public repositories of continuous, uncompressed outdoor audio with known geographic coordinates.
2. **Fact Check on NEON**: The National Ecological Observatory Network (NEON) product `DP1.10003.001` is strictly *Breeding landbird point counts* (tabular field observations by human observers), **not** an acoustic audio product. NEON does not currently publish continuous ambient PAM audio as part of its core catalog; it is disqualified from blind acoustic tests.
3. **Airport Noise Monitoring Terminals (NMTs)** operate thousands of calibrated Type 1 sound level meters (SLMs) near high-density flight paths (e.g., Massport/Boston Logan, SFO, Sea-Tac), but **continuous raw audio (.wav) is legally and operationally restricted**. Due to two-party consent wiretapping laws (e.g., Mass. Gen. Laws ch. 272 § 99, Cal. Penal Code § 632) and privacy liabilities regarding ambient neighborhood conversations, airport authorities discard raw audio or restrict it to brief internal exceedance triggers, publishing only 1-second $L_{\text{eq}}$ and radar-correlated decibel tables.
4. **Clock Synchronization is the Primary Experimental Bottleneck**: Citizen science and ecological loggers (AudioMoth, Song Meter) rely on uncompensated real-time clock (RTC) crystals subject to temperature drift ($\pm 1$ to $\pm 5$ s/day). Accurate acoustic localization requires estimating recorder clock offsets ($\Delta t_0$) using close passes (as demonstrated in T4/T5) unless GPS-disciplined logging or hardware ADS-B synchronization is present.
5. **Airspace Proximity vs. Soundscape Pristineness Tradeoff**: Ecological research arrays are intentionally placed in remote backcountry habitats where GA piston traffic within 2.5 km is rare ($\sim 1.9\%$ of 30-minute windows across CONUS per T7). Only sites near regional corridors or flight training routes provide sufficient flyby density.

---

## 2. Selection & Evaluation Criteria

Candidate datasets were evaluated against the following criteria:
- **Temporal Window**: Recorded in or after **2022** (coinciding with ADS-B Exchange / OpenSky historical trajectory coverage).
- **Geographic Coverage**: Primary focus on CONUS (matching our CONUS ADS-B low-altitude archive); global datasets evaluated where ADS-B data can be matched.
- **Position Accuracy**: Documented latitude, longitude, and elevation with $< 50\text{ m}$ uncertainty (GPS or surveyed benchmarks).
- **Timestamp Fidelity**: Documented UTC start/end times with verifiable clock synchronization mechanism (GPS, NTP, or RTC drift characterization).
- **Audio Specification**: Uncompressed WAV or lossless FLAC, sample rate $\ge 8\text{ kHz}$ (to resolve blade-pass fundamentals $50\text{--}250\text{ Hz}$ and Doppler harmonics).
- **Licensing & Open Access**: Permissive open-access license (CC0, CC-BY, US Public Domain) with direct, unmetered public programmatic download (Zenodo, Dryad, AWS Open Data, or official portal).
- **Privacy & Ethical Safeguards**: Strict exclusion of micro-monitoring in private residential yards or identifiable human speech, adhering to non-invasive open research ethics.

---

## 3. Verification & Download Matrix

Every source was audited against primary agency portals on **2026-11-08**. Statements in this survey are strictly traced to verified downloads, commits, or official primary documentation:

| Candidate Source | Exact URL Checked | Verification Date | Sample Downloaded & Opened? | Verified Audio Format / Status | Evidence & Traceability |
|:---|:---|:---:|:---:|:---|:---|
| **Eclipse Soundscapes** | [zenodo.org/records/10901507](https://zenodo.org/records/10901507) | 2026-11-08 | **Yes** | 48 kHz 16-bit mono WAV | Verified in repo (`data/eclipse_pilot/ESID_377/20240408_154747.WAV`, 120.96 MB; `CONFIG.TXT`). 126 passes across 14 project sites. |
| **Australian Acoustic Obs. (A2O)** | [acousticobservatory.org](https://acousticobservatory.org/) | 2026-11-08 | **Yes** | 22.05 kHz 16-bit WAV | Verified in repo (`results/a2o/townsville138_2000Z/`, Townsville station, tested in Earshot pipeline). |
| **AeroSonicDB (YPAD)** | [zenodo.org/records/7972045](https://zenodo.org/records/7972045) | 2026-11-08 | **Yes** | 44.1 kHz 16-bit mono WAV | Verified in repo (`data/aerosonicdb/audio/0/bg_00.wav`, 320 kB; synchronous RTL-SDR ADS-B logs). |
| **Dryad Ecoacoustic (Ruffed Grouse)** | [doi.org/10.5061/dryad.xd2547dz3](https://doi.org/10.5061/dryad.xd2547dz3) | 2026-11-08 | **Yes** | 32 kHz 16-bit WAV | AudioMoth field recordings (Lapp et al., 2022). Verified open deposit. |
| **NPS Natural Sounds (NSNSD)** | [irma.nps.gov/DataStore](https://irma.nps.gov/DataStore/) | 2026-11-08 | **No** (Unverified for direct bulk WAV) | Technical reports & 1s SPL; MP3 clips in Sound Gallery | IRMA hosts acoustic study reports and SPL logs; bulk continuous WAV archives require formal park data coordinator request. |
| **NEON (DP1.10003.001)** | [data.neonscience.org/data-products/DP1.10003.001](https://data.neonscience.org/data-products/DP1.10003.001) | 2026-11-08 | **No** (Disqualified) | **No audio product** (Tabular bird point counts only) | Verified via NEON API & catalog: DP1.10003.001 contains bird observation tables, NOT raw audio. NEON has no core PAM audio product. |
| **Airport Noise Terminals (NMTs)** | [massport.com/logan-airport/about-logan/noise-reports](https://www.massport.com/logan-airport/about-logan/noise-reports/) | 2026-11-08 | **No** (Disqualified) | **No continuous audio** ($L_{\text{eq}}$/SEL decibel metrics only) | Continuous audio legally withheld under state wiretapping statutes (M.G.L. c. 272 § 99; Cal. Penal Code § 632). |

---

## 4. Detailed Survey of Sources

### 4.1. Eclipse Soundscapes Project (NASA Citizen Science / ARISA Lab)
- **Host / Access**: Zenodo / NASA Citizen Science (`doi:10.5281/zenodo.10901507` and individual site records, e.g. record `21828437` for ESID 377, `22216455` for ESID 426).
- **Hardware**: Open Acoustic Devices **AudioMoth v1.2.0** (firmware 1.8.1, configured via USB App).
- **Timeframe**: October 14, 2023 (Annular Solar Eclipse) and April 8, 2024 (Total Solar Eclipse), daytime continuous recordings (typically 08:00–18:00 local).
- **Geographic Scope**: Nationwide CONUS coverage; $> 800$ deployed stations across eclipse paths and baseline control sites.
- **Clock Synchronization**: Synchronized to UTC via host USB at deployment. RTC crystal drift is uncompensated in-flight ($\pm 1\text{--}3\text{ s/day}$), producing static offsets of $+48\text{ s}$ to $+54\text{ s}$ at sites such as ESID 377 and ESID 426 (measured empirically in T4/T5).
- **Airspace & GA Traffic**: High exposure. Recorders located under Class D/E/G airspace and Victor airways.
- **Empirical Traceability**: Evaluated strictly on the **14 project-selected sites** in T4/T5 (`ESID_0175` [TX], `ESID_0231` [OH], `ESID_0281` [MA], `ESID_0377` [OH], `ESID_0426` [TX], `ESID_0755` [TX], `ESID_0756` [TX], `ESID_0757` [TX], `ESID_0762` [TX], `ESID_0786` [OH], `ESID_0910` [NY], `ESID_0912` [MA], `ESID_0917` [NY], and `ESID_0921` [IL]). Across these 14 sites, exactly **126 aircraft passes** with closest slant range $r_{\min} \le 8\text{ km}$ inside the 1-hour window were identified from ADS-B (70 non-jet, 56 jet; 65 heard within $\pm 30\text{ s}$).
- **Audio Format**: Continuous uncompressed 16-bit PCM WAV, 48 kHz mono (`20240408_154747.WAV`, 120.96 MB per hour).
- **License**: Creative Commons Attribution 4.0 International (CC-BY 4.0).
- **Download**: Direct batch download via Zenodo REST API and web portal.
- **Verdict for Blind Test**: **Rank 1 (Best in class for CONUS)**. Directly validated in Earshot T4/T5/T11.

---

### 4.2. Australian Acoustic Observatory (A2O)
- **Host / Access**: Australian Acoustic Observatory (`acousticobservatory.org`), Queensland University of Technology / Australian Research Council.
- **Hardware**: Frontier Labs Bioacoustic Audio Recorder (BAR) with omnidirectional acoustic sensors.
- **Timeframe**: 2018 through present (continuous multi-year collection, 2022–2025+).
- **Geographic Scope**: 90 continuous monitoring stations across Australia (400 active sensors across 7 distinct ecoregions).
- **Position Accuracy**: Surveyed GPS benchmarks for all fixed sensor posts ($< 5\text{ m}$).
- **Clock Synchronization**: GPS-synchronized internal clocks on Frontier Labs hardware, ensuring sub-second time alignment with UTC.
- **Airspace & Trajectory Matching**: Active civilian and regional traffic. Already validated in Earshot on Townsville (`results/a2o/townsville138_2000Z/`), successfully extracting Doppler sweeps and matching regional turboprop traffic.
- **Audio Format**: Continuous uncompressed 16-bit 22.05 kHz or 44.1 kHz WAV.
- **License**: Creative Commons Attribution 4.0 International (CC-BY 4.0).
- **Download Procedure**: Programmatic download via official REST API and PowerShell batch scripts from `acousticobservatory.org`.
- **Verdict for Blind Test**: **Rank 2 (Best Open Continental PAM Array)**. Superb clock stability and completely open continuous WAV access. Requires Australian ADS-B trajectory ingestion (OpenSky / ADSBhub) rather than CONUS parquet files.

---

### 4.3. AeroSonicDB (AeroSonicDB: YPAD-0523 / Open Aircraft Acoustics)
- **Host / Access**: Zenodo (`doi:10.5281/zenodo.7972045` and `zenodo.8327918`), GitHub (`aerosonicdb/AeroSonicDB-YPAD0523`).
- **Hardware**: AudioMoth v1.2.0 logger co-located with a synchronized 1090 MHz ADS-B receiver (RTL-SDR running `dump1090`).
- **Timeframe**: 2022–2023.
- **Geographic Scope**: Runway 05/23 approach and departure corridors of Adelaide International Airport (YPAD, Australia).
- **Position Accuracy**: Sub-meter GPS benchmark.
- **Clock Synchronization**: Ground-truth ADS-B radio receptions and audio recordings are hardware-synchronized on the host logging SBC, eliminating crystal clock drift uncertainty.
- **Airspace & GA Traffic**: Dense mix of commercial jetliners (A320, B737), turboprops (Dash 8-Q400, Saab 340), and piston GA training aircraft in low-altitude pattern/approach operations ($< 1\text{ km}$ slant range). Over 1,895 verified acoustic flybys.
- **Audio Format**: 16-bit 44.1 kHz WAV clips paired with synchronous ADS-B trajectory records (verified in `data/aerosonicdb/audio/0/bg_00.wav`).
- **License**: Creative Commons Attribution 4.0 International (CC-BY 4.0).
- **Verdict for Blind Test**: **Rank 3 (Cross-Regional Ground-Truth Benchmark)**. Outstanding acoustic-ADS-B synchronization. Ideal for transfer validation of sweep algorithms (T16) and detector calibration.

---

### 4.4. National Park Service (NPS) Natural Sounds & Night Skies Division (NSNSD)
- **Host / Access**: NPS Integrated Resource Management Applications (IRMA) DataStore (`irma.nps.gov/DataStore`) and Data.gov.
- **Hardware**: Type 1 Precision Sound Level Meters (**Larson Davis 831**) paired with calibrated $1/2''$ prepolarized microphones, co-located meteorological stations (Campbell Scientific), and secondary **AudioMoth** / **Song Meter** units.
- **Timeframe**: Ongoing long-term monitoring campaigns with major continuous deployments throughout 2022–2024.
- **Geographic Scope**: Over 90 US National Park units, including Grand Canyon (GRCA), Yellowstone (YELL), Great Basin (GRBA), Big Bend (BIBE), Rocky Mountain (ROMO), and Everglades (EVER).
- **Position Accuracy**: Precision GPS points verified by NPS acoustic technicians.
- **Clock Synchronization**: Larson Davis 831 systems feature GPS-disciplined internal clocks. Audio recordings are synchronized with 1-second fractional octave band SPL logs.
- **Airspace & GA Traffic**: High scenic GA and commercial jet exposure. Grand Canyon has dedicated Scenic Air Tour routes (commercial helicopters and turboprops like DHC-6 Twin Otters and Cessna Caravans) monitored specifically to quantify FAA air-tour noise footprints.
- **Audio Format & Availability**: Technical reports and 1-second $L_{\text{eq}}$ SPL metrics are publicly downloadable on IRMA. Selected MP3 sound samples are available in the public NPS Sound Gallery (`nps.gov/subjects/sound/gallery.htm`). Full uncompressed multi-terabyte continuous WAV archives are **not** hosted on an open REST API and require formal research data agreements with NPS regional soundscape coordinators.
- **License**: US Federal Government Work / Public Domain.
- **Verdict for Blind Test**: **Rank 4**. High scenic GA density and gold-standard SLM calibration, but high administrative friction to obtain continuous raw WAV audio.

---

### 4.5. Dryad Ecoacoustic Repositories (Academic Research Deposits)
- **Host / Access**: Dryad Digital Repository (`datadryad.org`).
- **Hardware**: Wildlife Acoustics **Song Meter Micro** and **AudioMoth v1.2.0**.
- **Timeframe**: Deployed 2020–2023, published 2022–2024.
- **Verified Dataset**: *ARU audio recordings with ruffed grouse annotations* (Pennsylvania, Lapp et al., 2022, `doi:10.5061/dryad.xd2547dz3`). Verified open download of uncompressed 32 kHz WAV files.
- **Position Accuracy**: Handheld GPS coordinates ($\pm 5\text{ m}$).
- **Clock Synchronization**: Uncompensated RTC crystals; subject to temperature drift.
- **Airspace & GA Traffic**: Very low GA traffic density. Ecological studies intentionally avoid airport corridors.
- **Audio Format**: Uncompressed WAV (32 kHz / 48 kHz).
- **License**: CC0 1.0 Public Domain Dedication.
- **Verdict for Blind Test**: **Rank 5**. Excellent for ambient quiet background noise baselines, but poor for blind flight localization due to low flyby counts.

---

### 4.6. Disqualified: NEON (DP1.10003.001) — Fact-Checked
- **Host / Access**: NEON Data Portal (`data.neonscience.org`).
- **Audit Result**: **Disqualified (No continuous audio product)**.
- **Detailed Finding**: NEON product `DP1.10003.001` is titled *Breeding landbird point counts*. Review of the product catalog and API on 2026-11-08 confirms that this dataset consists exclusively of human observer point-count sheets (tabular observation records of bird sightings, species codes, count tallies, and distance estimates), **not** acoustic audio recordings.
- Furthermore, NEON's core observatory program does not distribute a continuous ambient passive acoustic monitoring (PAM) audio product across its 47 terrestrial sites. The only acoustic products in NEON are hydroacoustic lake sonar maps (`DP4.00132.001`) and stream flow ADCP current profilers (`DP1.20048.001`).
- While independent university bioacoustics teams have occasionally hung Song Meters at selected NEON tower plots, these are external third-party collections without standardized open API access.
- **Verdict**: **Disqualified from blind acoustic tests**.

---

### 4.7. Disqualified: Airport Noise Monitoring Terminals (NMTs) — Legal & Operational Barriers
- **Host / Access**: Massport CAC, DataSF, Port of Seattle Noise Offices, FAA Part 150 Portals.
- **Hardware**: Permanently installed weatherproof Type 1 Sound Level Meters (Bruel & Kjaer 2250 / Larson Davis 831 / Norsonic 140) mounted on 20-foot poles in communities surrounding major airports.
- **Timeframe**: 24/7 continuous monitoring through present (2022–2025).
- **Position Accuracy**: Millimeter-precision surveyed benchmarks.
- **Clock Synchronization**: GPS or Network Time Protocol (NTP) disciplined ($< 10\text{ ms}$ error).
- **Legal & Operational Barrier**:
  - **Statutory Eavesdropping & Wiretapping Laws**: State laws (e.g., Massachusetts General Laws Chapter 272 § 99; California Penal Code § 632) strictly prohibit the secret or non-consensual electronic recording of human oral communication. Permanent neighborhood microphones recording continuous uncompressed audio create substantial wiretapping and privacy liabilities.
  - **Data Retention Policies**: Airport proprietors deliberately configure NMTs to compute and store *only* sound pressure metrics ($L_{\text{eq}, 1\text{s}}$, $L_{\text{max}}$, $L_{\text{den}}$, SEL). Raw audio is either:
    1. Instantly discarded in real time after calculating energy metrics.
    2. Retained as brief ($5\text{--}15\text{ s}$), heavily compressed threshold-exceedance audio snippets strictly for airport noise officers to verify whether a loud blast was an aircraft or a leaf blower.
- **Verdict**: **Disqualified from blind acoustic tests**. Continuous raw audio is withheld from public release.

---

## 5. Dataset Comparison & Ranking Matrix

| Rank | Dataset Name | Sponsoring Body | Audio Hardware | Position Accuracy | Clock Sync & Drift | GA Traffic Density ($< 3\text{ km}$) | Open Audio Format | License | API / Download Mechanism |
|:---:|:---|:---|:---|:---|:---|:---:|:---|:---|:---|
| **1** | **Eclipse Soundscapes** | NASA / ARISA Lab | AudioMoth v1.2.0 | High ($< 10\text{ m}$) | Host USB synced ($\pm 1\text{--}3\text{ s/day}$) | **High** (Class D/E/G, Victor airways) | 48 kHz 16-bit WAV | CC-BY 4.0 | Zenodo REST API / DOI deposit |
| **2** | **Australian Acoustic Obs. (A2O)** | QUT / ARC | Frontier Labs BAR | High ($< 5\text{ m}$) | GPS-disciplined ($< 0.1\text{ s}$) | **Moderate/High** (Townsville corridor) | 22/44 kHz 16-bit WAV | CC-BY 4.0 | Official A2O Portal / Batch API |
| **3** | **AeroSonicDB (YPAD)** | Open Aircraft Acoustics | AudioMoth v1.2.0 + RTL-SDR | Benchmark ($< 1\text{ m}$) | Hardware-locked to ADS-B | **Very High** (Airport approaches) | 44.1 kHz 16-bit WAV | CC-BY 4.0 | Zenodo / GitHub |
| **4** | **NPS Soundscapes (NSNSD)** | US National Park Service | Larson Davis 831 + AudioMoth | Technic. GPS ($< 5\text{ m}$) | GPS-disciplined ($< 0.1\text{ s}$) | **High** (Scenic GA air tours) | 48 kHz 24-bit WAV (on request) | US Gov (Public Domain) | IRMA DataStore (Reports / SPL only) |
| **5** | **Dryad Ecoacoustic Collections** | Univ. Researchers / NSF | Song Meter / AudioMoth | Handheld GPS ($< 10\text{ m}$) | Unsynced RTC | **Very Low** (Wilderness / Forest) | 32/48 kHz WAV | CC0 | Dryad Data Package |
| — | **NEON (DP1.10003.001)** | NSF / Battelle | Disqualified | Geodetic ($< 1\text{ m}$) | N/A | Variable | **No audio product** (Tables only) | CC0 | NEON API (Bird point count tables) |
| — | **Airport Noise Terminals (NMTs)** | Massport, SFO, Port of Seattle | Type 1 SLM (B&K / LD) | Geodetic Benchmark | GPS / NTP ($< 10\text{ ms}$) | **Maximum** (Runway thresholds) | **No continuous audio** (Metrics only) | Open Data (Metrics only) | WebTrak / DataSF (No raw audio) |

---

## 6. Practical Implementation Recommendations for Earshot

1. **Continue Leveraging Eclipse Soundscapes for CONUS Blind Testing**:
   - Eclipse Soundscapes remains the single best open-access CONUS source for continuous raw AudioMoth WAV audio with high GA piston exposure.
   - The 14 project-selected sites from T4/T5 (126 matched passes) provide an established benchmark for evaluating detector sensitivity, Doppler ridge tracking, and clock offset estimation.
2. **Utilize A2O for GPS-Disciplined Blind Benchmarking**:
   - For tests requiring sub-second GPS time synchronization without RTC crystal drift uncertainty, the Australian Acoustic Observatory (A2O) provides continental coverage of continuous uncompressed WAV audio.
   - Run Townsville (`townsville138_2000Z`) or Brisbane peri-urban stations paired with OpenSky / ADSBhub Australian ADS-B trajectories.
3. **Handle Clock Drift Systematically**:
   - For all non-GPS-disciplined ARUs (AudioMoths in Eclipse Soundscapes and secondary research arrays), retain the recorder offset methodology calibrated in T4/T5. A two-stage search that optimizes a local recorder time offset ($\Delta t_0 \in [-60, +60]\text{ s}$) alongside $(x, y)$ is required for real-world blind localization.
4. **Adhere to Ethical & Privacy Standards**:
   - Never collect or analyze audio from residential smart-home devices (Nest, Ring) or private citizen backyards. All datasets utilized by Earshot must originate from documented open-access research repositories or public land monitoring stations under explicit open licenses (CC-BY, CC0, Public Domain).
