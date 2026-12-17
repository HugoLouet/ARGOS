# -*- coding: utf-8 -*-
"""
Fictional test dataset for ARGOS (LA-ICP-MS, µXRF, ITRAX, dating,
sapwood/heartwood boundary, rainfall, temperature, piezometers).

Fictional site "Willowbrook": a poplar stand downstream of a (fictional)
chemical plant. Everything here is simulated; nothing is real data.

Usage:  python make_dataset.py <output folder> <lase template file>
"""

import os
import sys
import datetime as dt

import numpy as np
import pandas as pd

OUT = sys.argv[1]
LASE_TEMPLATE = sys.argv[2]
rng = np.random.default_rng(20261216)

RING_YEARS = np.arange(1975, 2025)          # rings of every core
ENV_YEARS = np.arange(1961, 2025)           # climate records
PIEZO_YEARS = np.arange(1981, 2025)         # groundwater monitoring


def zscore(s):
    return (s - s.mean()) / s.std()


# ---------------------------------------------------------------------------
# 1. Climate
# ---------------------------------------------------------------------------
DROUGHTS = {1976: -0.45, 1989: -0.25, 1990: -0.30, 2003: -0.45, 2015: -0.30,
            2018: -0.38, 2019: -0.30, 2020: -0.25, 2022: -0.45}
WET = {1981: 0.30, 1987: 0.25, 1999: 0.30, 2001: 0.35, 2013: 0.30, 2024: 0.30}

rain = pd.Series(450 * np.exp(rng.normal(0, 0.13, len(ENV_YEARS))),
                 index=ENV_YEARS)
for y, f in {**DROUGHTS, **WET}.items():
    rain[y] = 450 * (1 + f) * np.exp(rng.normal(0, 0.04))
rain = rain.round(1)

temp = pd.Series(15.4 + 0.035 * (ENV_YEARS - ENV_YEARS[0])
                 + rng.normal(0, 0.45, len(ENV_YEARS)), index=ENV_YEARS)
for y, f in DROUGHTS.items():
    temp[y] += 1.6 * (-f / 0.45)
temp = temp.round(2)

z_rain = zscore(rain)
z_temp = zscore(temp)


def lagged(series, y, lag, default=0.0):
    return series.get(y - lag, default)


# ---------------------------------------------------------------------------
# 2. Plant history (fictional)
#    E(y): atmospheric emissions of the plant (0..1)
#    S(y): strength of the groundwater plume source (0..1)
# ---------------------------------------------------------------------------
def emissions(y):
    if y < 1977:
        return 0.0
    if y < 1983:
        return (y - 1977) / 6
    if y <= 1995:
        return 1.0
    if y <= 2007:
        return 0.5
    return 0.08                       # filters installed in 2008


def plume_source(y):
    if y < 1978:
        return 0.0
    if y < 1985:
        return (y - 1978) / 7
    if y <= 1995:
        return 1.0
    if y <= 2005:
        return 1.0 - 0.02 * (y - 1995)
    return 0.8 * 0.5 ** ((y - 2005) / 4)   # pump-and-treat from 2006


SPILL_YEAR = 2011                    # accidental release (fire + spill)
ALL_YEARS = np.arange(1955, 2026)
E = pd.Series([emissions(y) for y in ALL_YEARS], index=ALL_YEARS)
E[SPILL_YEAR] += 1.5                 # airborne pulse, same year
S = pd.Series([plume_source(y) for y in ALL_YEARS], index=ALL_YEARS)
spill_gw = pd.Series(0.0, index=ALL_YEARS)
spill_gw[SPILL_YEAR], spill_gw[SPILL_YEAR + 1], spill_gw[SPILL_YEAR + 2] = 0.9, 0.45, 0.15

# Regional leaded petrol (same for every tree)
Pb_regional = pd.Series([0.15 + 1.05 * np.clip((2001 - y) / 26, 0, 1)
                         for y in ALL_YEARS], index=ALL_YEARS)


# ---------------------------------------------------------------------------
# 3. Piezometers
# ---------------------------------------------------------------------------
STATIONS = {
    # name: (lag of the plume in years, attenuation, first year)
    "PZ1": (0, 1.0, 1981),           # next to the plant (zone 1)
    "PZ2": (3, 0.45, 1981),          # 600 m downstream (zone 2)
    "PZ3": (0, 0.0, 1990),           # upstream control (zone 3)
}
piezo_rows = []
gw = {}                              # station -> DataFrame (true values)
for st, (lag, att, first) in STATIONS.items():
    rows = []
    for y in ALL_YEARS:
        s = att * (S.get(y - lag, 0) + (spill_gw.get(y - lag, 0) if st != "PZ3" else 0))
        pumping = 0.8 if (st == "PZ1" and y >= 2006) else 0.0
        depth = (2.6 - 0.45 * lagged(z_rain, y, 0) - 0.25 * lagged(z_rain, y, 1)
                 + pumping + rng.normal(0, 0.08))
        rows.append({
            "Year": y,
            "Water depth (m)": depth,
            "Cl- (mg/L)": 60 + 2500 * s + rng.normal(0, 25),
            "Hg (µg/L)": 0.03 + 3.0 * s * np.exp(rng.normal(0, 0.12)),
            "As (µg/L)": 2.0 + 6.0 * s + rng.normal(0, 0.4),
            "Ba (µg/L)": 70 - 22 * (depth - 2.6) + rng.normal(0, 5),
            "Ca (mg/L)": 105 + 0.25 * (y - 1981) + rng.normal(0, 6),
            "Na (mg/L)": 25 + 1500 * s + rng.normal(0, 15),
            "TOC (mg/L)": 2.5 + 9 * s + abs(rng.normal(0, 0.8)),
        })
    df = pd.DataFrame(rows).set_index("Year")
    gw[st] = df
    out = df.loc[first:2024].copy().round(
        {"Water depth (m)": 2, "Cl- (mg/L)": 0, "Hg (µg/L)": 3, "As (µg/L)": 2,
         "Ba (µg/L)": 1, "Ca (mg/L)": 1, "Na (mg/L)": 0, "TOC (mg/L)": 1})
    out = out.clip(lower=0)
    if st == "PZ3":                  # As rarely analysed upstream -> mostly empty
        keep = rng.random(len(out)) < 0.2
        out.loc[~keep, "As (µg/L)"] = np.nan
    gaps = rng.random(out.shape) < 0.03          # a few missing analyses
    gaps[:, 0] = False
    out = out.mask(gaps)
    out.insert(0, "Station", st)
    piezo_rows.append(out.reset_index())
piezo = pd.concat(piezo_rows, ignore_index=True)
piezo = piezo[["Station", "Year"] + [c for c in piezo.columns if c not in ("Station", "Year")]]


# ---------------------------------------------------------------------------
# 4. Cores
# ---------------------------------------------------------------------------
CORES = {
    # id: zone, station, boundary year, growth factor, facing-the-plant factor
    "1-2_North": dict(zone=1, station="PZ1", boundary=2009, growth=0.95, atm=1.35),
    "1-2_South": dict(zone=1, station="PZ1", boundary=2010, growth=1.10, atm=0.75),
    "2-4_North": dict(zone=2, station="PZ2", boundary=2008, growth=1.00, atm=1.10),
    "3-1_North": dict(zone=3, station="PZ3", boundary=2011, growth=0.90, atm=1.00),
}
ZONE_ATM = {1: 1.0, 2: 0.35, 3: 0.06}

LA_ELEMENTS = ["C13", "Na23", "Mg24", "Al27", "P31", "Cl35", "K39", "Ca44",
               "Mn55", "Fe56", "Ni60", "Cu63", "Zn66", "As75", "Sr88",
               "Ba137", "Hg202", "Pb208"]
EL = {iso: "".join(c for c in iso if c.isalpha()) for iso in LA_ELEMENTS}

# Radial migration (years, Gaussian sigma) and intra-ring pattern
MIGRATION = {"Cl": 1.5, "Na": 1.2, "K": 1.0, "Mg": 0.6, "P": 0.6}
LATEWOOD = {"Ca": 0.15, "Sr": 0.15, "Mn": 0.25, "K": -0.10, "P": -0.10,
            "Ba": 0.10}

tree_tree_effect = {"1-2": 1.0, "2-4": 1.05, "3-1": 0.97}


def ring_widths(core_id, info):
    tree = core_id.split("_")[0]
    age = RING_YEARS - RING_YEARS[0]
    base = 1.55 + 2.6 * np.exp(-age / 11)
    clim = (1 + 0.30 * z_rain.loc[RING_YEARS].values
            + 0.10 * z_rain.loc[RING_YEARS - 1].values
            - 0.10 * z_temp.loc[RING_YEARS].values)
    w = base * np.clip(clim, 0.35, None) * info["growth"] * tree_tree_effect[tree]
    w *= np.exp(rng.normal(0, 0.07, len(w)))
    return pd.Series(np.round(w, 3), index=RING_YEARS)


def smooth_years(values, sigma):
    if sigma <= 0.3:
        return values
    k = np.arange(-4, 5)
    ker = np.exp(-0.5 * (k / sigma) ** 2)
    ker /= ker.sum()
    padded = np.pad(values, 4, mode="edge")
    return np.convolve(padded, ker, mode="valid")


def annual_concentrations(core_id, info):
    """True annual concentration (ppm) per ring, before intra-ring pattern."""
    zone, st = info["zone"], info["station"]
    g = gw[st]
    atm = info["atm"] * ZONE_ATM[zone]
    bnd = info["boundary"]
    rows = []
    for y in RING_YEARS:
        sap = 1 / (1 + np.exp(-(y - bnd - 0.5) / 0.6))       # 0 heartwood, 1 sapwood
        gwl = g.loc[y - 1]                                    # 1-year uptake lag
        zr, zr1 = z_rain[y], z_rain[y - 1]
        c = {
            "C": 480000.0,
            "Na": 28 + 0.035 * gwl["Na (mg/L)"],
            "Mg": 240 + 190 * sap,
            "Al": 8.0,
            "P": 55 + 130 * sap,
            "Cl": 110 + 0.22 * gwl["Cl- (mg/L)"] + 60 * E[y] * atm,
            "K": 620 + 1250 * sap + 300 * sap * max(0, y - bnd) / 15,
            "Ca": 1250 + 9.0 * (2024 - y),                    # radial trend
            "Mn": 17 * (1 + 0.30 * zr + 0.15 * zr1),          # wet years
            "Fe": 11.0,
            "Ni": 0.45,
            "Cu": 2.2,
            "Zn": 11 + 4.5 * E[y] * atm + 3.0 * Pb_regional[y],
            "As": 0.03 + 0.025 * gwl["As (µg/L)"],
            "Ba": 3.5 + 0.035 * gwl["Ba (µg/L)"],
            "Hg": 0.012 + 0.055 * gwl["Hg (µg/L)"] + 0.11 * E[y] * atm,
            "Pb": Pb_regional[y] + 0.45 * E[y] * atm,
        }
        c["Mn"] = max(c["Mn"], 4)
        c["Sr"] = c["Ca"] / 125
        rows.append(c)
    df = pd.DataFrame(rows, index=RING_YEARS)
    for el in df.columns:
        if el == "C":
            continue
        df[el] *= np.exp(rng.normal(0, 0.07, len(df)))
        df[el] = smooth_years(df[el].values, MIGRATION.get(el, 0))
    df["Sr"] = df["Ca"] / 125 * np.exp(rng.normal(0, 0.04, len(df)))
    return df


cores = {}
for cid, info in CORES.items():
    w = ring_widths(cid, info)
    D = w[::-1].cumsum()[::-1]            # D[y] = distance of the pith-side end of ring y
    D = pd.Series(D.values, index=RING_YEARS)
    cores[cid] = dict(info=info, width=w, D=D, annual=annual_concentrations(cid, info),
                      length=float(D[RING_YEARS[0]]))


def profile(cid, x, line_offset=0.0, latewood=True):
    """
    Concentrations (ppm) at distances x (mm from the bark) of one core.
    Returns (DataFrame of concentrations, density/yield factor, ring year).
    line_offset shifts the ring boundaries (curved rings across a map).
    """
    c = cores[cid]
    years_desc = RING_YEARS[::-1]                     # 2024 ... 1975
    ends = c["D"].loc[years_desc].values + line_offset  # increasing
    starts = np.concatenate([[line_offset], ends[:-1]])
    idx = np.clip(np.searchsorted(ends, x, side="left"), 0, len(ends) - 1)
    year = years_desc[idx]
    width = ends[idx] - starts[idx]
    f = np.clip((ends[idx] - x) / width, 0, 1)        # 0 earlywood ... 1 latewood
    dens = 0.82 + 0.40 * f ** 2
    ann = c["annual"].loc[year]
    out = {}
    for el in ann.columns:
        v = ann[el].values.copy()
        if latewood and el in LATEWOOD:
            v *= 1 + LATEWOOD[el] * (2 * f - 1)
        out[el] = v
    out = pd.DataFrame(out)
    # Dust on the bark side (outer 1.5 mm): Al, Fe
    dust = np.exp(-np.clip(x - line_offset, 0, None) / 0.6)
    out["Al"] *= 1 + 5 * dust
    out["Fe"] *= 1 + 4 * dust
    return out, dens, year


def true_annual_means(cid, step=0.05):
    """Annual mean of the point values, as ARGOS computes it (answer key)."""
    x = np.arange(0, cores[cid]["length"], step)
    conc, _, year = profile(cid, x)
    conc["Year"] = year
    return conc.groupby("Year").mean()


# ---------------------------------------------------------------------------
# 5. LA-ICP-MS raw runs (CSV + .LASE)
# ---------------------------------------------------------------------------
SPEED = 0.1                          # mm/s (ScanSpeed=100 µm/s)
DT = 0.5301                          # s between two sweeps
DELAY = 1.2                          # transport delay (s)
GAP = 60.0                           # s between two lines
STD_LEN = 3.0                        # mm, standard lines
SENS = {"C13": 1.5, "Na23": 500, "Mg24": 300, "Al27": 1200, "P31": 30,
        "Cl35": 15.0, "K39": 100, "Ca44": 15, "Mn55": 3000, "Fe56": 800,
        "Ni60": 400, "Cu63": 1200, "Zn66": 250, "As75": 300, "Sr88": 4000,
        "Ba137": 600, "Hg202": 3000, "Pb208": 6000}
BACKGROUND = {"C13": 300000, "Na23": 30000, "Mg24": 200, "Al27": 1800,
              "P31": 250000, "Cl35": 12000, "K39": 50000, "Ca44": 100000,
              "Mn55": 300, "Fe56": 200000, "Ni60": 400, "Cu63": 700,
              "Zn66": 150, "As75": 200, "Sr88": 50, "Ba137": 60,
              "Hg202": 400, "Pb208": 50}
DWELL = {iso: (0.02 if iso in ("Pb208", "As75", "Ni60", "Cu63", "Ba137", "Cl35")
               else 0.006) for iso in LA_ELEMENTS}
DWELL["Hg202"] = 0.05
DRIFT = {iso: (-0.20 if iso in ("Hg202", "Pb208") else -0.12) for iso in LA_ELEMENTS}
DRIFT["C13"] = -0.10

STANDARD = "STD-WOOD-A"
QC = "QC-PLANT-B"
STD_CONC = {"C": 450000, "Na": 1500, "Mg": 2500, "Al": 400, "P": 2000,
            "Cl": 3000, "K": 15000, "Ca": 15000, "Mn": 200, "Fe": 300,
            "Ni": 5, "Cu": 20, "Zn": 60, "As": 2, "Sr": 80, "Ba": 50,
            "Hg": 1.5, "Pb": 10}
QC_CONC = {"C": 420000, "Na": 900, "Mg": 1800, "Al": 250, "P": 2600,
           "Cl": 1200, "K": 22000, "Ca": 9000, "Mn": 60, "Fe": 180,
           "Ni": 2.1, "Cu": 9.5, "Zn": 35, "As": 0.6, "Sr": 45, "Ba": 22,
           "Hg": 0.40, "Pb": 3.2}
MATRIX_YIELD = {STANDARD: 1.4, QC: 1.1, "wood": 0.75}


def run_lines(blocks):
    """blocks: list of (lase name, core id or None, x_start, length mm, line idx)."""
    t = 40.0
    lines = []
    for name, cid, x0, length, j in blocks:
        on = t
        off = on + length / SPEED
        lines.append(dict(name=name, cid=cid, x0=x0, length=length, line=j,
                          on=on, off=off))
        t = off + GAP
    return lines, t


def la_signal(lines, t_end, run_seed):
    r = np.random.default_rng(run_seed)
    time = np.round(0.5923 + DT * np.arange(int((t_end + 20) / DT)), 4)
    T = time[-1]
    expected = {iso: np.zeros_like(time) for iso in LA_ELEMENTS}
    for ln in lines:
        # samples covered by this line, including the washout tail
        sel = (time >= ln["on"] + DELAY) & (time <= ln["off"] + DELAY + 15)
        tt = time[sel]
        x = np.clip((tt - ln["on"] - DELAY) * SPEED, 0, ln["length"])
        rise = np.clip((tt - ln["on"] - DELAY) / 1.0, 0, 1)
        tail = np.where(tt > ln["off"] + DELAY,
                        np.exp(-(tt - ln["off"] - DELAY) / 1.8), 1.0)
        env = rise * tail
        if ln["cid"] is None:
            conc_src = STD_CONC if ln["name"].startswith(STANDARD) else QC_CONC
            mat = MATRIX_YIELD[STANDARD if ln["name"].startswith(STANDARD) else QC]
            het = np.exp(r.normal(0, 0.03, len(tt)))
            conc = {el: np.full(len(tt), v) * (het if el != "C" else 1)
                    for el, v in conc_src.items()}
            dens = np.ones(len(tt))
        else:
            n_lines = 5
            offset = 0.03 * (ln["line"] - (n_lines - 1) / 2) / 2
            prof, dens, _ = profile(ln["cid"], ln["x0"] + x, line_offset=offset)
            # 50 µm spot: slight smoothing along the line
            k = np.array([0.25, 0.5, 0.25])
            conc = {el: np.convolve(np.pad(prof[el].values, 1, mode="edge"), k, "valid")
                    for el in prof.columns}
            mat = MATRIX_YIELD["wood"]
        flick = np.exp(r.normal(0, 0.03, len(tt)))       # plasma flicker (all masses)
        for iso in LA_ELEMENTS:
            drift = 1 + DRIFT[iso] * tt / T
            expected[iso][sel] += (SENS[iso] * conc[EL[iso]] * mat * dens
                                   * drift * env * flick)
    data = {"Time [Sec]": time}
    for iso in LA_ELEMENTS:
        bg = BACKGROUND[iso] * (1 + 0.05 * time / T)
        lam = (expected[iso] + bg) * DWELL[iso]
        data[iso] = r.poisson(np.clip(lam, 0, None)) / DWELL[iso]
    return pd.DataFrame(data)


def write_csv(df, path, stem, day):
    with open(path, "w", newline="\r\n", encoding="latin-1") as f:
        f.write(f"D:\\LASER\\2026\\{day} {stem}.b\\{stem}.d\n")
        f.write("Intensity Vs Time,CPS\n")
        f.write(f"Acquired      : {day} 09:09:58 using Batch {day} {stem}.b\n")
        f.write(",".join(df.columns) + "\n")
        for row in df.itertuples(index=False):
            f.write(f"{row[0]:.4f}," + ",".join(f"{v:.2f}" for v in row[1:]) + "\n")
        f.write(f"\n          Printed:{day} 17:42:05\n")


def write_lase(lines, path, day):
    with open(LASE_TEMPLATE, encoding="latin-1") as f:
        template = f.read().replace("\r\n", "\n").split("\n")
    scan1 = template[2]
    parts = scan1.split('","')
    pre, abl = parts[1], parts[2]                     # pre-ablation / ablation settings
    tail_start = next(i for i, l in enumerate(template) if l.startswith("[GasControl"))
    tail = template[tail_start:]
    tail = [("SerialNumber=000000" if l.startswith("SerialNumber=") else l) for l in tail]
    clock0 = dt.datetime.strptime(f"{day} 09:10:20.602", "%Y-%m-%d %H:%M:%S.%f")

    def stamp(sec):
        t = clock0 + dt.timedelta(seconds=sec)
        return t.strftime("%Y/%m/%d %H:%M:%S.") + f"{t.microsecond // 1000:03d}"

    out = ["[Scans]", template[1]]
    ypos = {}
    for k, ln in enumerate(lines, start=1):
        base = ln["name"].split(" - ")[0]
        y0 = ypos.setdefault(base, 2000 + 12000 * len(ypos))
        y = y0 + 50.0 * (ln["line"] - 1)
        xs, xe = 4000.0, 4000.0 + ln["length"] * 1000
        data = (f"SpotCount=2;Spot0.Pass1.Position.Start={xs:.0f},{y:.0f},20150;"
                f"Spot0.Pass1.Time.Start={stamp(ln['on'])};"
                f"Spot0.Pass1.Time.LaserOn={stamp(ln['on'])};"
                f"Spot1.Pass1.Position.End={xe:.0f},{y:.0f},20210;"
                f"Spot1.Pass1.Time.End={stamp(ln['off'])};"
                f"Spot1.Pass1.Time.LaserOff={stamp(ln['off'])};"
                f"ExpectedLaseTime={ln['length'] / SPEED:.1f};"
                f"ScanLength={ln['length'] * 1000:.1f}")
        out.append(f'Scan{k}=Line,"{ln["name"]}",0,0,2,'
                   f'"{xs:.2f},{y:.2f},20150.00;{xe:.2f},{y:.2f},20210.00",'
                   f'"{pre}","{abl}","{data}"')
    with open(path, "w", newline="\r\n", encoding="latin-1") as f:
        f.write("\n".join(out + tail))


def standard_block(block_no):
    out = []
    for name in (STANDARD, QC):
        for j in (2 * block_no - 1, 2 * block_no):
            out.append((f"{name} - line_{j}", None, 0.0, STD_LEN, j))
    return out


def core_lines(lase_core, cid, x0, length):
    return [(f"{lase_core} - line_{j}", cid, x0, length, j) for j in range(1, 6)]


L12N = cores["1-2_North"]["length"]
split = round(L12N * 0.52, 2)
RUNS = {
    "run1": dict(day="2026-11-05", stem="Willowbrook_run1", blocks=(
        standard_block(1)
        + core_lines("1-2_north_part_1", "1-2_North", 0.0, split)
        + core_lines("1-2_north_part_2", "1-2_North", split, round(L12N - split, 2))
        + standard_block(2)
        + core_lines("1-2_south", "1-2_South", 0.0, round(cores["1-2_South"]["length"], 2))
        + standard_block(3))),
    "run2": dict(day="2026-11-06", stem="Willowbrook_run2", blocks=(
        standard_block(1)
        + core_lines("2-4_north", "2-4_North", 0.0, round(cores["2-4_North"]["length"], 2))
        + standard_block(2)
        + core_lines("3-1_north", "3-1_North", 0.0, round(cores["3-1_North"]["length"], 2))
        + standard_block(3))),
}


# ---------------------------------------------------------------------------
# 6. µXRF maps (one .txt per element, lines x points) and ITRAX profiles
# ---------------------------------------------------------------------------
UXRF_STEP = 0.040
UXRF_LINES = 30
UXRF = {  # element: (counts per ppm per density, background counts)
    "Al": (0.05, 4.0), "Cl": (0.06, 6.0), "K": (0.035, 3.0), "Ca": (0.06, 5.0),
    "Mn": (0.25, 1.5), "Fe": (0.4, 2.0), "Zn": (0.35, 1.5), "Sr": (0.6, 1.0),
    "Pb": (2.5, 1.0),
}
ITRAX_COLS = ["Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Mn", "Fe",
              "Ni", "Cu", "Zn", "As", "Rb", "Sr", "Ba", "Hg", "Pb"]
ITRAX = {  # element: (counts per ppm per density, background)
    "Mg": (0.05, 5), "Al": (0.9, 30), "P": (1.6, 60), "Cl": (2.2, 250),
    "K": (25.0, 300), "Ca": (14.0, 400), "Mn": (6.0, 20), "Fe": (25.0, 80),
    "Ni": (60.0, 600), "Cu": (40.0, 250), "Zn": (55.0, 350), "As": (60.0, 10),
    "Sr": (6.0, 10), "Ba": (4.0, 40), "Hg": (150.0, 300), "Pb": (450.0, 120),
}


def uxrf_maps(cid, x0, length):
    n = int(round(length / UXRF_STEP))
    x = x0 + UXRF_STEP * np.arange(n)
    maps = {el: np.zeros((UXRF_LINES, n), dtype=int) for el in UXRF}
    field = rng.normal(0, 1, (UXRF_LINES, n))
    for j in range(UXRF_LINES):
        offset = 0.18 * (j - (UXRF_LINES - 1) / 2) / (UXRF_LINES - 1)
        prof, dens, _ = profile(cid, x, line_offset=offset)
        het = np.exp(0.06 * field[j])
        for el, (k, bg) in UXRF.items():
            lam = k * prof[el].values * dens * het + bg
            maps[el][j] = rng.poisson(lam)
    return maps


def itrax_profile(cid):
    step = 0.2
    x = np.round(np.arange(0, cores[cid]["length"], step), 1)
    prof, dens, _ = profile(cid, x)
    out = {"distance (mm)": x}
    for el in ITRAX_COLS:
        if el in ITRAX:
            k, bg = ITRAX[el]
            lam = k * prof[el].values * dens + bg
        elif el == "Si":
            lam = np.full(len(x), 60.0) * dens
        elif el == "S":
            lam = (300 + 500 * (prof["K"].values / prof["K"].max())) * dens
        elif el == "Ar":
            lam = 2400 * (1.35 - 0.55 * dens)
        elif el == "Rb":
            lam = 0.12 * prof["K"].values * dens + 30
        out[el] = rng.poisson(np.clip(lam, 0, None) * np.exp(rng.normal(0, 0.05, len(x))))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 7. Write everything
# ---------------------------------------------------------------------------
def mkdir(*parts):
    p = os.path.join(OUT, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def to_xlsx(df, path, sheet="Sheet1", index=False):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name=sheet, index=index)
        ws = xw.sheets[sheet]
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 40)


# 7a. LA-ICP-MS
d_la = mkdir("1_LA-ICP-MS")
run_info = {}
for k, (run, cfg) in enumerate(RUNS.items()):
    lines, t_end = run_lines(cfg["blocks"])
    df = la_signal(lines, t_end, 100 + k)
    write_csv(df, os.path.join(d_la, f"{cfg['stem']}.csv"), cfg["stem"], cfg["day"])
    write_lase(lines, os.path.join(d_la, f"{cfg['day']}_{cfg['stem']}.lase"), cfg["day"])
    run_info[run] = dict(lines=lines, rows=len(df), duration=t_end)

std_table = pd.DataFrame({
    "element": LA_ELEMENTS,
    STANDARD: [STD_CONC[EL[i]] for i in LA_ELEMENTS],
    f"{QC} (reference values, for checking)": [QC_CONC[EL[i]] for i in LA_ELEMENTS],
})
to_xlsx(std_table, os.path.join(d_la, "standard_concentrations.xlsx"))

# 7b. µXRF
d_ux = mkdir("2_uXRF")
for cid, parts in {"1-2_North": [(1, 0.0, split), (2, split, L12N - split)],
                   "3-1_North": [(None, 0.0, cores["3-1_North"]["length"])]}.items():
    tree, orient = cid.split("_")
    for part, x0, length in parts:
        maps = uxrf_maps(cid, x0, length)
        for el, m in maps.items():
            stem = (f"{tree}_part_{part}_{orient}_{el}" if part else f"{tree}_{orient}_{el}")
            with open(os.path.join(d_ux, stem + ".txt"), "w", newline="\r\n") as f:
                for row in m:
                    f.write(";".join(str(v) for v in row) + "\n")

# 7c. ITRAX
d_it = mkdir("3_ITRAX")
for cid in CORES:
    to_xlsx(itrax_profile(cid), os.path.join(d_it, f"{cid}.xlsx"), sheet=f"{cid}_result")

# 7d. Dating (one file per core) - this folder is the "Dating folder"
d_dat = mkdir("4_Dating")
for cid, c in cores.items():
    dat = pd.DataFrame({"Year": RING_YEARS[::-1],
                        "Distance (mm)": np.round(c["D"].loc[RING_YEARS[::-1]].values, 3)})
    to_xlsx(dat, os.path.join(d_dat, f"dating_{cid}.xlsx"))

# 7e. Sapwood / heartwood boundary
d_b = mkdir("5_Sapwood_heartwood")
bnd = pd.DataFrame({"Sample": [cid.lower() for cid in CORES],
                    "Boundary year": [c["boundary"] for c in CORES.values()]})
to_xlsx(bnd, os.path.join(d_b, "sapwood_heartwood_boundary.xlsx"))

# 7f. Environment
d_env = mkdir("6_Environment")
to_xlsx(pd.DataFrame({"Year": ENV_YEARS, "Rainfall (mm)": rain.values}),
        os.path.join(d_env, "rainfall.xlsx"))
to_xlsx(pd.DataFrame({"Year": ENV_YEARS, "Temperature (°C)": temp.values}),
        os.path.join(d_env, "temperature.xlsx"))
to_xlsx(piezo, os.path.join(d_env, "piezometers.xlsx"))

# 7g. Answer key (true values) - not to be loaded in ARGOS
d_key = mkdir("7_Answer_key")
with pd.ExcelWriter(os.path.join(d_key, "true_annual_concentrations_ppm.xlsx"),
                    engine="openpyxl") as xw:
    for cid in CORES:
        t = true_annual_means(cid).round(4)
        t.index.name = "Year"
        t.sort_index(ascending=False).to_excel(xw, sheet_name=cid)
with pd.ExcelWriter(os.path.join(d_key, "true_scenario_series.xlsx"),
                    engine="openpyxl") as xw:
    pd.DataFrame({"Year": ALL_YEARS, "Plant emissions (0-1)": E.values,
                  "Groundwater plume source (0-1)": S.values,
                  "Spill groundwater pulse (0-1)": spill_gw.values,
                  "Regional leaded petrol Pb (ppm in wood)": Pb_regional.values}
                 ).to_excel(xw, sheet_name="Scenario", index=False)
    pd.DataFrame({cid: c["width"] for cid, c in cores.items()}).rename_axis(
        "Year").to_excel(xw, sheet_name="Ring widths (mm)")

# Summary for the README
summary = {cid: dict(length=round(c["length"], 1), boundary=c["info"]["boundary"])
           for cid, c in cores.items()}
summary["split_1-2_North"] = split
summary["runs"] = {r: dict(rows=v["rows"], duration_h=round(v["duration"] / 3600, 2),
                           n_lines=len(v["lines"])) for r, v in run_info.items()}
pd.Series({"summary": repr(summary)}).to_json(os.path.join(OUT, "..", "gen_summary.json"))
print(summary)
