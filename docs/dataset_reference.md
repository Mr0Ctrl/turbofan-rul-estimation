# NASA C-MAPSS Dataset Reference (`FD001` & `FD002`)

This document explains the structure, physical meaning, and preprocessing treatment of every file and column in the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset used in this project.

---

## 1. Raw Files (`data/raw/`)

For each subset (e.g., `FD001`), there are three space-delimited text files with no header row:

| File | Rows (`FD001`) | Columns | Purpose |
| :--- | :---: | :---: | :--- |
| `train_FD001.txt` | 20,631 | 26 | Complete run-to-failure telemetry for 100 training engines. Each engine ends at failure (`RUL = 0`). |
| `test_FD001.txt` | 13,096 | 26 | Truncated telemetry for 100 isolated test engines stopped at some cycle *prior* to failure. |
| `RUL_FD001.txt` | 100 | 1 | Ground-truth Remaining Useful Life (cycles) remaining **after the final recorded cycle** of each engine in `test_FD001.txt`. |

> **Note on `FD002` (Optional Extension):** `scripts/download_data.sh --all` also supports downloading `FD002` (`train_FD002.txt`, `test_FD002.txt`, `RUL_FD002.txt`). While `FD001` has 1 sea-level operating condition and 1 fault mode (High-Pressure Compressor degradation), `FD002` introduces 6 distinct flight regimes, requiring regime clustering (`K`-Means on `op_setting_1..3`) and per-regime normalization.

---

## 2. Column Schema (26 Columns)

### A. Index Columns (2)

| Index | Name | Meaning | Pipeline Treatment |
| :---: | :--- | :--- | :--- |
| 1 | `unit_id` | Engine identifier (`1`–`100`) | Used strictly to group trajectories and perform zero-leakage 80/20 engine-level train/val splitting. Never used as a model input. |
| 2 | `cycle` | Operational flight cycle (`1, 2, ...`) | Used to order time steps and compute `RUL = min(max_cycle - cycle, 125)` on training data. |

### B. Operational Flight Settings (3)

| Index | Name | Physical Meaning | Treatment in `FD001` |
| :---: | :--- | :--- | :--- |
| 3 | `op_setting_1` | Altitude | Constant (~0, sea level) — excluded from model input |
| 4 | `op_setting_2` | Mach number | Constant (~0) — excluded from model input |
| 5 | `op_setting_3` | Throttle Resolver Angle (TRA) | Constant (100) — excluded from model input |

### C. Engine Sensor Channels (21)

Measurements span the turbofan gas path: **Fan $\rightarrow$ Low-Pressure Compressor (LPC) $\rightarrow$ High-Pressure Compressor (HPC) $\rightarrow$ Combustor $\rightarrow$ High-Pressure Turbine (HPT) $\rightarrow$ Low-Pressure Turbine (LPT) $\rightarrow$ Nozzle**.

| Index | Name | Symbol | Physical Description | `FD001` Status | Corr. with `RUL_clipped` |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 6 | `s_1` | `T2` | Total temperature at fan inlet | **Dropped** (constant) | — |
| 7 | `s_2` | `T24` | Total temperature at LPC outlet | **Kept** | `-0.678` |
| 8 | `s_3` | `T30` | Total temperature at HPC outlet | **Kept** | `-0.655` |
| 9 | `s_4` | `T50` | Total temperature at LPT outlet | **Kept** | `-0.757` |
| 10 | `s_5` | `P2` | Pressure at fan inlet | **Dropped** (constant) | — |
| 11 | `s_6` | `P15` | Total pressure in bypass-duct | **Dropped** (near-constant) | `-0.108` |
| 12 | `s_7` | `P30` | Total pressure at HPC outlet | **Kept** | `+0.733` |
| 13 | `s_8` | `Nf` | Physical fan speed | **Kept** | `-0.625` |
| 14 | `s_9` | `Nc` | Physical core speed | **Kept** | `-0.462` |
| 15 | `s_10` | `epr` | Engine pressure ratio (`P50 / P2`) | **Dropped** (constant) | — |
| 16 | `s_11` | `Ps30` | Static pressure at HPC outlet | **Kept** | `-0.775` |
| 17 | `s_12` | `phi` | Ratio of fuel flow to `Ps30` | **Kept** | `+0.749` |
| 18 | `s_13` | `NRf` | Corrected fan speed | **Kept** | `-0.624` |
| 19 | `s_14` | `NRc` | Corrected core speed | **Kept** | `-0.370` |
| 20 | `s_15` | `BPR` | Bypass ratio | **Kept** | `-0.721` |
| 21 | `s_16` | `farB` | Burner fuel-air ratio | **Dropped** (constant) | — |
| 22 | `s_17` | `htBleed` | Bleed enthalpy | **Kept** | `-0.681` |
| 23 | `s_18` | `Nf_dmd` | Demanded fan speed | **Dropped** (constant) | — |
| 24 | `s_19` | `PCNfR_dmd` | Demanded corrected fan speed | **Dropped** (constant) | — |
| 25 | `s_20` | `W31` | HPT coolant bleed | **Kept** | `+0.705` |
| 26 | `s_21` | `W32` | LPT coolant bleed | **Kept** | `+0.707` |

---

## 3. Physical Intuition Behind Degradation Signatures (`FD001`)

- **Why some sensors correlate negatively and others positively:** As the High-Pressure Compressor degrades, compressor efficiency drops. To sustain the demanded thrust at sea-level full throttle, the controller increases fuel/rotor speeds (`s_8, s_9, s_13`) and gas-path temperatures (`s_2, s_3, s_4`) rise as RUL approaches `0` (**negative correlation** with RUL). Conversely, compressor discharge pressure (`s_7`) and coolant bleed (`s_20, s_21`) fall as RUL approaches `0` (**positive correlation** with RUL).
- **Why RUL is capped at `125` cycles:** During early engine operation, sensors remain near a flat healthy baseline with no detectable wear. Capping `RUL_max = 125` prevents models from fitting arbitrary high cycle numbers before degradation begins.
