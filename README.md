# Erasing and Regenerating the Direction of the Turbulent Cascade

Reproducibility package (code, archived datasets, and figure scripts) accompanying the *Journal of Fluid Mechanics* manuscript:

> **Erasing and regenerating the direction of the turbulent cascade**  
> Y. Zhao, D. Zhou, and H. Zhang

<!-- After linking this repository to Zenodo and creating Release v1.0.0, replace the badge below with your Zenodo DOI badge:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

---

## Repository Structure

```text
.
├── README.md                          # Overview and reproduction instructions
├── LICENSE                            # MIT (code) + CC-BY-4.0 (archived data)
├── CITATION.cff                       # Machine-readable citation metadata
├── .zenodo.json                       # Zenodo release metadata
├── DATA_AVAILABILITY_STATEMENT.md     # Ready-to-paste JFM Data Availability Statement
├── requirements.txt                   # Python dependencies
├── data/
│   ├── initial_fields/                # 10 archived 64^3 Set L & L+ initial fields (low0.npz–low9.npz)
│   ├── controls/                      # Crossed norm/direction & Frozen NAT records (complete_control_records.csv, control_summary.csv, control_results/)
│   ├── bands/                         # Fourier-band histories (t <= 2) and endpoint sensitivity CSVs
│   ├── haar_initial_slope/            # Exact (|k| <= 8) & Monte Carlo 3-way Haar initial-slope datasets (CSV & JSON)
│   └── legacy_tables/                 # RNG seed table (CASE_RANDOM_INPUTS.md) & checkpoint audit CSVs
├── src/
│   ├── solver/
│   │   └── archived_step.cpp          # Core C++ pseudospectral 3D Navier–Stokes & box-filtered flux kernel
│   ├── haar_initial_slope/
│   │   ├── exact.cpp                  # Exact C++ conditional Haar initial-slope calculator (|k| <= 8)
│   │   ├── radial.cpp                 # Exact C++ radial-norm channel calculator
│   │   ├── task1.py                   # End-to-end Haar MC & exact three-way decomposition driver
│   │   ├── radial_audit.py            # Radial-channel verification script
│   │   ├── restricted_tangent.py      # Restricted tangent-vector audit
│   │   ├── audit_archived.py          # Directional-derivative audit
│   │   └── finalize.py                # Summary aggregation & checks
│   ├── controls_and_bands/
│   │   ├── summarize.py               # Aggregates control_results/ into summary tables
│   │   ├── endpoint_sensitivity.py    # Computes Fourier-band half-rise endpoint sensitivity
│   │   ├── run_controls.py            # Reference driver for crossed reconstructions
│   │   ├── extend_bands.py            # Reference driver for extended t = 2 band histories
│   │   └── initial_slope.py           # Reference driver for archived initial-slope runs
│   └── figures/
│       ├── plot_fig1_v2_matrix.py     # Generates Figure 1 (pure-vector PDF + 600 DPI PNG)
│       └── plot_new_evidence.py       # Generates Figures 4 & 6 from archived CSVs
└── figures/                           # Reference vector PDFs matching the manuscript (12 figures)
```

---

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A C++17 compiler (`g++` with OpenMP support, e.g. `g++ -O3 -fopenmp -shared -fPIC`) is required only if you recompile `src/haar_initial_slope/exact.cpp`, `radial.cpp`, or `src/solver/archived_step.cpp`.

### 2. Reproduce Figure 1 (Conceptual Schematic)

```bash
python3 src/figures/plot_fig1_v2_matrix.py --out-dir ./figures_repro
```

To embed native **Times New Roman** on Windows/macOS (or by pointing to local `times*.ttf` files):

```bash
python3 src/figures/plot_fig1_v2_matrix.py --out-dir ./figures_repro --require-tnr
```

### 3. Reproduce Figures 4 & 6 (Crossed Reconstructions & Extended Bands)

```bash
python3 src/figures/plot_new_evidence.py
```

### 4. Re-run the Exact & Monte Carlo Haar Initial-Slope Decomposition (§4.3 & Fig. 7)

Using the included $64^3$ initial fields in `data/initial_fields/`:

```bash
python3 src/haar_initial_slope/task1.py   --inputs data/initial_fields   --out ./repro_haar_out
```

---

## External Data Note (JHTDB)

The static high-Reynolds-number ($Re_\lambda pprox 433$) diagnostics in the manuscript use publicly available snapshots from the **Johns Hopkins Turbulence Databases** (`isotropic1024coarse`, https://turbulence.pha.jhu.edu/). Raw JHTDB snapshots and personal authentication tokens are intentionally excluded from this repository; users should obtain an individual JHTDB token directly from JHU to download raw cutouts.

---

## Publishing on GitHub & Minting a Zenodo DOI

1. Create a new public repository on GitHub and push the contents of this directory (`git init && git add . && git commit -m "Initial public release v1.0.0"`).
2. Sign in to [Zenodo](https://zenodo.org/) with your GitHub account, go to **GitHub** settings, and toggle archiving **ON** for this repository.
3. On GitHub, create a Release tagged `v1.0.0`. Zenodo will automatically archive the snapshot using `.zenodo.json` and mint a permanent DOI (`10.5281/zenodo.XXXXXXX`).
4. Paste the minted DOI into `DATA_AVAILABILITY_STATEMENT.md` and the manuscript's Data Availability section.
