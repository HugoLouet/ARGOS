# ARGOS test dataset — fictional site "Willowbrook"

**Everything in this folder is simulated.** The site, the plant, the trees, the
standards and every value are fictional. The dataset exists to test and
demonstrate ARGOS: each file has the format ARGOS reads, and the data hide
known events that the ARGOS tools should find.

The correct answers are in `7_Answer_key/`. Do not load that folder in ARGOS.

---

## 1. Scenario

A stand of poplars grows downstream of a fictional chemical plant. The
plant releases mercury, chloride, lead and zinc to the air. It also feeds
a groundwater plume (Cl⁻, Na, Hg, As) that flows towards the trees.

| Zone | Tree | Position | Groundwater well |
|---|---|---|---|
| 1 | 1-2 | Next to the plant | PZ1 |
| 2 | 2-4 | 600 m downstream | PZ2 (plume arrives 3 years later, 45 % of PZ1) |
| 3 | 3-1 | Upstream, control | PZ3 (no plume) |

The plant lies **north** of the trees. North-facing cores receive more
airborne pollution than south-facing ones.

### Timeline of the hidden events

| Years | Event | Where to see it |
|---|---|---|
| 1975 → 2001 | Regional leaded petrol phase-out: Pb declines in **every** tree | Pb, all cores (inter-sample correlation, Mantel) |
| 1977 → 1983 | Plant starts; airborne emissions rise | Hg, Pb, Zn, Cl (zone 1 ≫ zone 2 ≫ zone 3) |
| 1978 → 1985 | Groundwater plume builds up | PZ1 Cl⁻, Hg, Na, As; trees 1 year later |
| 1983 → 1995 | Maximum emissions and plume | Hg plateau ≈ 0.3 ppm (zone 1) |
| 1996 → 2007 | Emissions halved | Hg, Pb decrease |
| 2006 | Pump-and-treat starts at PZ1: plume halves every 4 years, water table 0.8 m deeper at PZ1 | PZ1 chemistry and water depth; Cl, Hg in zone 1 trees |
| 2008 | Filters installed: airborne emissions almost stop | Hg, Pb, Zn |
| **2011** | **Fire and spill at the plant**: airborne pulse (same year) and groundwater pulse (2011–2013) | Hg ×3 and Pb spike in the **2011** ring of 1-2 North, weaker in 1-2 South; Cl/Hg bump at PZ1, trees +1 year |
| 1976, 1989–90, 2003, 2015, 2018–20, 2022 | Droughts: low rainfall, high temperature, deeper water table | Narrow rings, **low Mn** the same year |
| 1981, 1987, 1999, 2001, 2013, 2024 | Wet years | Wide rings, high Mn |

### Tree physiology (also simulated)

- **Sapwood/heartwood boundary:** K, P and Mg jump at the boundary year
  (1-2 North 2009, 1-2 South 2010, 2-4 North 2008, 3-1 North 2011).
- **Radial trend:** Ca increases slowly towards the pith, and Sr follows Ca.
  Ca and Sr correlate strongly because they share a trend, not because of an
  event. This is the "common trend" trap described in the ARGOS help.
- **Radial migration:** Cl, Na and K are smoothed over 1–1.5 rings because
  these elements move in the wood.
- **Intra-ring pattern:** latewood is denser and richer in Ca, Sr, Mn and Ba,
  and poorer in K and P. Rings are therefore visible on the maps and in the
  raw signals.
- **Dust on the bark side:** Al and Fe are high in the outer 1.5 mm. The
  **Y window** button helps with this.
- **Uptake lag:** groundwater elements (Cl, Na, As, Ba and part of Hg) appear
  in the tree **1 year** after they appear in the well.
- **Detection limit:** in zone 3, Hg (≈ 0.015 ppm) is close to the LA-ICP-MS
  detection limit, so the control tree shows noise for Hg. This is on purpose.

---

## 2. Files and how to load them in ARGOS

### `1_LA-ICP-MS/` — raw data, two runs

| File | Content |
|---|---|
| `Willowbrook_run1.csv` + `2026-11-05_Willowbrook_run1.lase` | Cores 1-2 North (2 parts) and 1-2 South |
| `Willowbrook_run2.csv` + `2026-11-06_Willowbrook_run2.lase` | Cores 2-4 North and 3-1 North |
| `standard_concentrations.xlsx` | Concentrations (ppm) of the calibration standard |

Each run starts, continues in the middle and ends with 2 lines of the
standard **STD-WOOD-A** and 2 lines of the check material **QC-PLANT-B**.
Each core is measured with 5 parallel lines at 100 µm/s. The sensitivity
drifts by −12 % over the run (−20 % for Hg and Pb), so the drift correction
has something to correct.

**Main menu → LA-ICP-MS → Quantification → Quantify:**

1. Select the three files of a run, then click **Adjust times**. The
   ablation windows should already sit on the signal.
2. **Sample(s):** `1-2_north` and `1-2_south` (run 1), or `2-4_north` and
   `3-1_north` (run 2).
3. **Standard:** `STD-WOOD-A`.
4. **Internal standard:** `C13`, concentration **48 %** (carbon in wood).
5. Save the quantified data as `.npy` for the Data Analysis menu.

**Checking the quantification:** the column `QC-PLANT-B (reference values)`
gives the true values of the check material. To compare, quantify the
`QC-PLANT-B` lines as a sample, with **42 %** carbon. Only the first column of
the file (`STD-WOOD-A`) is used for the calibration.

The **Raw** mode (non-quantified intensities, cps) reads the same files.

### `2_uXRF/` — µXRF maps (one `.txt` per element)

The maps cover core 1-2 North in 2 parts (`1-2_part_1_North_Ca.txt`, …) and
core 3-1 North in 1 part (`3-1_North_Ca.txt`, …). Each file has 30 lines
of points spaced 0.040 mm. The elements are Al, Ca, Cl, Fe, K, Mn, Pb, Sr
and Zn.

**Main menu → XRF:** use format `.txt`, unit `cps`, distance step `0.040 mm`
and column separator `;`. Merged cores are created automatically.

### `3_ITRAX/` — ITRAX profiles (one `.xlsx` per core)

Each file has a `distance (mm)` column (0.2 mm step, 0 = bark) and 20
elements, in counts.

**Main menu → XRF:** use format `.xlsx`, unit `cps`, distance column
`distance (mm)` in `mm`.

Load the µXRF data and the ITRAX data **separately**: they use the same
sample names, for example `1-2_North`.

### `4_Dating/` — the "Dating folder"

The folder holds one file per core, `dating_<core>.xlsx`, with the columns
`Year` and `Distance (mm)`. Each distance is the end of the ring measured
from the bark (0 = bark). The rings cover 1975–2024.

Select **this folder** with **Dating Folder**. ARGOS also computes the ring
widths from it. The folder must contain only dating files.

### `5_Sapwood_heartwood/`

`sapwood_heartwood_boundary.xlsx` has the columns `Sample` (for example
`1-2_north`) and `Boundary year`.

### `6_Environment/`

| File | Columns |
|---|---|
| `rainfall.xlsx` | Year, Rainfall (mm) — growing season, 1961–2024 |
| `temperature.xlsx` | Year, Temperature (°C) — growing-season mean, 1961–2024 |
| `piezometers.xlsx` | Station, Year, Water depth (m), Cl- (mg/L), Hg (µg/L), As (µg/L), Ba (µg/L), Ca (mg/L), Na (mg/L), TOC (mg/L) |

The piezometers are PZ1 and PZ2 (1981–2024) and PZ3 (1990–2024). About 3 %
of the analyses are missing, as in real monitoring data. As is almost never
measured at PZ3, so ARGOS drops that column (more than 70 % missing).

### `7_Answer_key/` — do not load in ARGOS

- `true_annual_concentrations_ppm.xlsx`: true annual mean of every element,
  one sheet per core. This is what *Annual mean profiles* should give after
  the LA-ICP-MS quantification.
- `true_scenario_series.xlsx`: emission, plume, spill and leaded-petrol
  curves, and the true ring widths.

### `8_Generator/`

`make_dataset.py` is the script that made the dataset. Change the scenario
and run it again, with a real `.lase` file as a template:
`python make_dataset.py <output folder> <file.lase>`.

---

## 3. What ARGOS should show

"Run" means the ARGOS code was run on these files, without the graphical
interface, and gave the result shown. "Design" means the data were built
to show it, but that ARGOS tool was not run.

| ARGOS tool | Expected result | Checked |
|---|---|---|
| Quantification | Annual means match the answer key: correlation r ≥ 0.97 for Hg, Pb, Cl, Mn, K, Ca and Zn (zones 1–2), mean bias below 10 %. Drift corrected with 3 standard blocks. Zone 3 Hg is near the detection limit (noisy, biased high). | Run |
| Multi-part merge | `1-2_North_part_1` and `part_2` joined into `1-2_North_merged`, 101.5 mm. | Run |
| Annual mean profiles | Hg: zone 1 peaks in 1987–1989, zone 2 later (1994) and lower, zone 3 flat. 2011 ring of 1-2 North = 3.3 × the 2010 ring. Sapwood boundary found for every core. | Run |
| Year-window statistics | Hg in 1-2 North: 1985–1995 mean 0.32 ppm (CI95 0.31–0.34) vs 2015–2024 0.05 ppm (CI95 0.04–0.06). | Run |
| Lagged correlation (all elements, 1-2 North, PZ1 + rainfall) | Mn vs Rainfall: lag 0, r ≈ +0.8. Cl vs PZ1 Cl⁻: lag +1, r ≈ +0.9. **Trap:** K vs PZ1 Cl⁻ gives r ≈ −0.85, a common trend (recent sapwood vs declining plume), not a cause. | Run |
| Comparison with environmental data | Window opens with the English piezometer headers; MOY/AN works; boundary year shown. | Run |
| Inter-sample correlation | Pb very similar between all trees (Spearman r ≥ 0.87, regional source); Hg much less (zone effect). Ca–Sr r ≈ 0.93 (shared trend). | Run (same calculation) |
| PCA | Hg, Cl and Na on the same side of PC1 (plume); K, P and Mg together (sapwood); Ca and Sr together (trend). | Simple PCA, not ARGOS's |
| Elemental map / Line plot | Rings visible (latewood bands); Hg and Pb peak at the 2011 ring in 1-2 North; dust (Al, Fe) at the bark; K step at the sapwood boundary. | Design |
| XRF / LA-ICP-MS comparison | Same profiles for Ca, Mn, Zn, Pb, K, Cl, Sr, Fe and Al. ITRAX annual means follow the true values (r ≥ 0.92 in 1-2 North, except Hg which is noisy by design). | Partly run |
| Mantel test | Matrices of zone 1 cores closer to each other than to zone 3. | Design |

**Lagged correlation:** select **all elements**. The tool applies a CLR
transformation, which expresses each element relative to the selected ones.
With only 2–3 elements, the results mostly reflect the other selected
elements.
