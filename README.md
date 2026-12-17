# ARGOS

**ARGOS** is a desktop application for **dendrochemistry**: it turns raw
chemical measurements made along tree cores into dated, quantified element
profiles, and helps relate them to environmental records (rainfall,
temperature, groundwater).

It handles three analytical techniques:

- **LA-ICP-MS** (laser ablation ICP-MS)
- **µXRF** (micro X-ray fluorescence, elemental maps)
- **ITRAX** core scanner profiles (or any XRF profile in Excel format)

ARGOS is written in Python with a PyQt5 interface. Ready-to-use programs are
built for Windows, macOS and Linux, so Python is not needed to run it.

**User manual:** [ARGOS User Manuel (PDF)](ARGOS%20User%20Manual.pdf)
explains how to use every module, step by step.

---

## Features

### LA-ICP-MS
- Reads the instrument export (`.csv`) and the laser log (`.lase`).
- Detects the ablation start and end times automatically. You can then adjust them in an interactive window, together with the background intervals.
- Subtracts the background, with optional removal of outliers (moving-median / MAD filter).
- Quantifies against an external standard, with internal-standard correction.
- Corrects drift by interpolating between standard measurement blocks.
- Computes limits of detection (LOD).
- Works on raw data (counts) without quantification.
- Shows elemental maps and line profiles.
- Joins cores measured in several parts.
- Exports to Excel or CSV.

### µXRF and ITRAX
- Imports µXRF maps (`.txt`) and Excel profiles, with unit conversion (cps, ppm, %, mg/kg…).
- Shows maps and line profiles, with log, normalisation and smoothing options.
- Joins cores measured in several parts.

### Dating and statistics
- Dates every measurement point from a dating file (year ↔ distance), and computes ring widths.
- Shows the sapwood / heartwood boundary on every graph.
- Computes annual mean profiles for each core.
- Compares cores with rainfall, temperature and piezometric (groundwater) data.
- Compares µXRF and LA-ICP-MS measurements of the same core.
- Builds correlation matrices (Spearman or Pearson, optional CLR transform). It also runs Mantel tests and inter-sample correlations.
- Runs principal component analysis (PCA), with environmental variables.
- Computes lagged correlations between elements and environmental series.
- Gives statistics over a chosen window of years.

---

## Download

Download the program for your system from the
[**Releases**](../../releases) page:

| System | File |
|---|---|
| Windows | `ARGOS-windows.zip` → unzip, then run `ARGOS.exe` |
| macOS (M1, M2… chips) | `ARGOS-mac-apple-silicon.zip` |
| macOS (Intel) | `ARGOS-mac-intel.zip` |
| Linux | `ARGOS-linux.tar.gz` |

The programs are not digitally signed yet, so your system may warn you the
first time:

- **Windows**: on the blue "Windows protected your PC" screen, click
  **More info** → **Run anyway**.
- **macOS**: open the app once. Then go to **System Settings → Privacy &
  Security** and click **Open Anyway**.
- **Linux**: extract the archive and run `./ARGOS`.

When it runs as a program, ARGOS keeps its working files in
`Documents/ARGOS`.

---

## Documentation

The [**ARGOS User Manuel**](ARGOS%20User%20Manuel.pdf) (PDF, at the root of
this repository) explains how to install ARGOS and use each module. It covers
loading the data, the processing options and how to read the results.

---

## Try it with the test dataset

The [`test_dataset/`](test_dataset) folder contains a complete, **fictional**
dataset. It includes LA-ICP-MS runs with standards, µXRF maps, ITRAX profiles,
dating files, sapwood/heartwood boundaries, rainfall, temperature and
piezometers. The data were built to show trends and events that ARGOS can
reveal, and an answer key gives the expected results.

Its [README](test_dataset/README.md) explains the scenario and which file to
load at each step.

---

## Run from the source code

Requirements: Python 3.10 or later (tested with 3.12) and these libraries:

```
pip install PyQt5 numpy pandas matplotlib scipy seaborn scikit-learn openpyxl xlrd
```

Then run:

```
python src/ARGOS.py
```

You can also open `src/ARGOS.py` in Spyder and run it.

---

## Build the program yourself

- **On GitHub**: the workflow in `.github/workflows/build.yml` builds the
  four versions.
  - Run it from **Actions → Build ARGOS → Run workflow**; the programs then
    appear under *Artifacts* on the run's page.
  - Publishing a release also runs it, and attaches the programs to the
    release.
- **On your computer**: install the libraries listed above and
  `pyinstaller`, then run `python build.py` (`--help` lists the options).
  The result is in the `dist/` folder.

---

## Repository structure

```
ARGOS User Manuel.pdf   user manual
src/             ARGOS source code (ARGOS.py is the main file) and logo
test_dataset/    fictional dataset to test ARGOS
build.py         builds the program with PyInstaller (all systems)
.github/         automatic builds on GitHub (they run build.py)
```

---

## Sample naming

ARGOS recognises the core, orientation, part and line from the names used
in the files, for example:

```
1-2_north_part_1 - line_3
```

In this example:
- `1-2` is the sample (zone-tree);
- `north` is the orientation (north, south, east, west, or French nord, sud, est, ouest);
- `part_1` is the part of a core measured in several pieces (optional);
- `line_3` is the ablation line.

The test dataset follows these conventions.

---

## How to cite

A paper describing ARGOS has been submitted for publication:

> Louet, H., Desaultya, A.-M., Thiagarajah--Honoré, M., & Chalot, M.
> *ARGOS: open-source software for processing, visualising and analysing
> dendrochemical data.* Submitted.

The full reference will be added here once the paper is published. Until
then, if you use ARGOS in your work, please cite this repository:

> Louet, H., Desaultya, A.-M., Thiagarajah--Honoré, M., & Chalot, M. (2026).
> *ARGOS: open-source software for processing, visualising and analysing
> dendrochemical data.* https://github.com/HugoLouet/ARGOS

---

## License

ARGOS is free software, distributed under the
[GNU General Public License v3.0](LICENSE). You may use, study, modify and
share it. Modified versions that you distribute must stay under the same
license.

## Authors

Hugo Louet, Anne-Marie Desaultya, Miléna Thiagarajah--Honoré and
Michel Chalot.

Questions, bug reports and suggestions are welcome in the
[Issues](../../issues) tab.
