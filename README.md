# Remaining Useful Life (RUL) Estimation in Aircraft Gas Turbine Engines


A deep learning and machine learning benchmark pipeline for predictive maintenance in aerospace systems, utilizing multi-sensor degradation telemetry from the NASA C-MAPSS dataset.

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 1. Project Overview

Predictive maintenance in safety-critical aerospace applications requires accurate, early detection of mechanical degradation before functional failure occurs. This project implements an end-to-end telemetry processing and regression pipeline designed to predict the **Remaining Useful Life (RUL)** of commercial turbofan engines.

The pipeline processes continuous multi-channel sensor streams (temperatures, pressures, rotor speeds, fuel flow ratios) across operational cycles. It contrasts conventional feature-engineered machine learning models against deep spatial and recurrent neural architectures, evaluating both standard regression loss and an asymmetric aerospace penalty metric. Edge-deployable predictive maintenance is targeted as a proposed downstream application, supported by model size and inference latency profiling.

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 2. Dataset & Features

- **Source:** NASA Prognostics Center of Excellence — Commercial Modular Aero-Propulsion System Simulation (C-MAPSS).
- **Primary Subset (`FD001`):** Single sea-level operating condition and single fault mode (High-Pressure Compressor degradation). Selected as the primary benchmark to isolate temporal degradation dynamics without multi-regime confounding.
  - *Note on `FD002` (Optional Extension):* `FD002` introduces 6 distinct operational flight regimes, requiring regime clustering ($K$-Means on operational settings) and condition-specific normalization before modeling.
- **Trajectory Units (`FD001`):** 100 run-to-failure engine trajectories for training (split 80/20 at the engine level into 80 train / 20 validation engines); 100 isolated test trajectories with ground-truth final RUL.
- **Input Channels:**
  - 3 Operational Flight Settings (Altitude, Mach number, Throttle resolver angle).
  - 21 Multi-point Engine Sensors (Total temperatures, bypass ratio, bleed static pressure, physical fan/core speeds, coolant bleed).

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 3. Data Processing & Pipeline Architecture

```
[ Raw C-MAPSS Sensor Logs ]
            │
            ▼
[ Variance Filtering ] ──────────> Drop flat-line/constant sensor channels (7 channels removed)
            │
            ▼
[ Min-Max Normalization ] ───────> Scale dynamic telemetry per sensor to [0, 1] range
            │
            ▼
[ Piece-wise Linear Target ] ────> Clip early RUL to upper plateau (RUL_max = 125 cycles)
            │
            ▼
[ Sliding-Window Extraction ] ───> Segment time-series into 3D tensors: (Batch, Window=30, Features=14)
            │
            ├───> [ Statistical Aggregation ] ──> Random Forest / SVR (Baseline)
            │
            ├───> [ 1D Spatial Feature Map ]  ──> 1D-CNN (Temporal Conv Layers)
            │
            └───> [ Temporal Memory States ]  ──> Bi-LSTM / GRU (Recurrent Engine)
```

1. **Feature Pruning:** Constant sensor outputs with zero variance across cycles in `FD001` (sensors 1, 5, 6, 10, 16, 18, 19) are removed, leaving 14 informative sensor channels.
2. **Engine-Level Split (Zero Leakage):** Training engines are split 80% / 20% strictly by unique `unit_id` before any scaling or windowing, ensuring validation engines represent completely unseen physical assets.
3. **Training-Only Normalization:** `MinMaxScaler` (range $[0, 1]$) is fitted **exclusively on the 80% training split** and applied without refitting to the validation split and isolated test set.
4. **Piece-wise Linear RUL Labeling:** Real-world components do not degrade linearly from cycle 0. An initial healthy operating plateau is modeled by capping training labels at $RUL_{\max} = 125$:
   $$\text{RUL}(t) = \min(T_{\text{max}} - t,\ 125)$$
   For test trajectories, only the final sliding window of each engine is evaluated against the official `RUL_FD001.txt` ground truth.
5. **Sliding-Window Generation (Sequence-to-Point):** Continuous 2D tabular logs are segmented with window length $T = 30$ and stride $1$, mapping each $(30 \times 14)$ sensor window $(t - T + 1 \dots t)$ to the scalar target $\text{RUL}(t)$.

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 4. Benchmark Models

To fulfill rigorous academic and industrial evaluation standards, three distinct paradigms are implemented and compared:

| Architecture | Model Class | Core Layers / Configuration | Primary Role |
| :### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

--- | :### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

--- | :### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

--- | :### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

--- |
| **Baseline ML** | Random Forest / SVR | Statistical summaries (mean, std, min, max, slope across $T=30$) | Conventional benchmark baseline |
| **ANN Config 1** | 1D-CNN | Conv1D (Filters: 64/32, Kernel: 3) + BatchNorm + ReLU + MaxPool1D + Dense Head | Local temporal pattern extraction |
| **ANN Config 2** | Bi-LSTM / GRU | 2-Layer Bi-directional LSTM (Hidden: 64) + Spatial Dropout (0.2) + Fully Connected Linear Head | Long-range degradation history tracking |

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 5. Evaluation Metrics

Models are evaluated on the official isolated test trajectory set using two complementary criteria:

### A. Symmetric Distance Metrics
- **Root Mean Squared Error (RMSE):** Penalizes large deviations uniformly.
- **Mean Absolute Error (MAE):** Quantifies average absolute cycle prediction drift.

### B. Asymmetric NASA Aerospace Scoring Function ($S$)
In aviation operations, **a late prediction is catastrophically more dangerous than an early prediction** (predicting 20 cycles left when the engine fails in 5 leads to in-flight shutdown; predicting 5 cycles left when 20 remain merely causes premature maintenance).

$$\text{Error } d_i = \hat{RUL}_i - RUL_i$$

$$S = \sum_{i=1}^{N} s_i, \quad s_i = \begin{cases} e^{-d_i / 13} - 1, & d_i < 0 \text{ (Early prediction)} \\ e^{d_i / 10} - 1, & d_i \ge 0 \text{ (Late prediction)} \end{cases}$$

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 6. Project Structure

```text
├── data/
│   ├── raw/                  # Original C-MAPSS text files (train_FD001.txt, test_FD001.txt, RUL_FD001.txt)
│   └── processed/            # Normalized and windowed numpy arrays
├── notebooks/
│   ├── 01_eda_and_filtering.ipynb
│   └── 02_model_prototyping.ipynb
├── scripts/
│   └── download_data.sh      # Automated C-MAPSS dataset downloader
├── src/
│   ├── data_pipeline.py      # Normalization, clipping, and sliding window generator
│   ├── models_baseline.py    # Random Forest / SVR implementations
│   ├── models_ann.py         # PyTorch 1D-CNN and Bi-LSTM architectures
│   └── evaluate.py           # RMSE, MAE, and asymmetric NASA scoring functions
├── results/
│   ├── figures/              # Degradation curves, predictions vs ground truth
│   └── metrics_summary.csv   # Comparative performance benchmark table
├── requirements.txt
└── README.md
```

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 7. Quickstart & Reproducibility

### Setup Environment
```bash
git clone https://github.com/Mr0Ctrl/turbofan-rul-estimation.git
cd turbofan-rul-estimation
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Download Dataset & Run Benchmark Pipeline
```bash
# 1. Download NASA C-MAPSS Dataset (FD001 by default; pass --all for FD001 & FD002)
chmod +x scripts/download_data.sh
./scripts/download_data.sh

# 2. Preprocess Data
python src/data_pipeline.py --dataset FD001 --window-size 30

# 3. Train and Evaluate All Models (ML Baseline + 1D-CNN + Bi-LSTM)
python src/evaluate.py --dataset FD001 --epochs 100 --batch-size 64
```

### C. Stage-Wise Degradation & Computational Cost Analysis
- **Degradation Stage Breakdown:** Error metrics (RMSE, MAE, NASA Score) stratified across early-life ($\text{RUL} > 80$), mid-life ($30 \le \text{RUL} \le 80$), and late critical degradation ($\text{RUL} < 30$) stages.
- **Efficiency Profiling:** Comparison of trainable parameter count, training duration, serialized model size, and per-window inference latency ($\text{ms}$) across Random Forest/SVR, 1D-CNN, and Bi-LSTM/GRU to assess feasibility for proposed edge deployment.

---

## 8. Planned Experiments & Milestones

- [ ] Complete exploratory data analysis (EDA) and identify non-informative sensor channels.
- [ ] Implement robust sliding window tensor generator with zero-leakage engine-level splits.
- [ ] Train and optimize Random Forest baseline over statistical window aggregations.
- [ ] Build, tune, and train 1D-CNN in PyTorch using MSE loss.
- [ ] Build, tune, and train Bi-LSTM in PyTorch using custom asymmetric penalization loss.
- [ ] Benchmark all models under symmetric (RMSE/MAE) and asymmetric (NASA Score) metrics, including stage-wise degradation error analysis.
- [ ] Profile model size, memory usage, and inference latency ($ms$) across all architectures (evaluating feasibility for proposed edge deployment).
