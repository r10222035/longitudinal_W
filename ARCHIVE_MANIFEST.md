# `longitudinal_W` Archive Manifest (Same-Sign $W^\pm W^\pm$ VBS Polarization Study)

**Milestone Date:** 2026-12-18  
**Physics Channel:** Electroweak Same-Sign $W^\pm W^\pm jj$ VBS Polarization ($W_{\mathrm{L}}W_{\mathrm{L}}$, $W_{\mathrm{L}}W_{\mathrm{T}}$, $W_{\mathrm{T}}W_{\mathrm{T}}$ in the $WW$-cmf frame, $\sqrt{s}=13~\text{TeV}$, $\mathcal{L}=139~\mathrm{fb}^{-1}$)  
**Manuscript Blueprint:** `Note/same_sign_ww_wrap/OUTLINE.md`, `Note/same_sign_ww_wrap/main.tex`, `Note/same_sign_ww_wrap/paper_framework.tex`

---

## 1. Cluster Shared Storage Paths (Source of Truth for Large Data)

Large ROOT, HepMC, LHE, and Parquet datasets live **only on the NCTS Intel cluster** (never synced to local laptops/desktops):

| Asset | Cluster / Path | Notes |
| :--- | :--- | :--- |
| **Central ROOT Storage (MG5+Pythia8+Delphes)** | NCTS-Intel: `/datagpunas-1/fyhsieh/vbs_project/MG_sample/` | Shared 80 TB NAS mounted uniformly across login, CPU, and GPU nodes. |
| **AMD Event Gen Staging** | NCTS-AMD: `/amd05-1/fyhsieh/longitudinal_W/Sample/MG5/` | Generated on `amd02`–`amd05` (`MG5_aMC_v3_7_0` + Pythia 8.312 + DelphesHepMC2), transferred to Intel `/datagpunas-1/`. |
| **High-Level SR Parquet (32 features)** | `Sample/Parquet/batch_sr_parquet_mg_sample` (on NCTS-Intel) | Used by `DNN/` (Dense-NN). |
| **Low-Level Constituent Parquet (EFlow)** | `Sample/Parquet/batch_lowlevel_constituent_mg_sample` (on NCTS-Intel) | Used by `CNN/` (EventCNN) and `ParT/` (Particle Transformer). |
| **Conda Environments** | NCTS-Intel: `/datagpunas-1/fyhsieh/conda/` | `PyTorch_Env` (primary ML/stats), `vbs_wl`, `ROOT`; NCTS-AMD: `MG`. |

---

## 2. Signal-Region Effective Cross Sections (`DNN/config.py`)

Derived from generator cross sections $\sigma_{\mathrm{gen}}$ (AMD 1M sample) multiplied by full 2.11M Signal Region selection efficiencies $\varepsilon_{\mathrm{SR}}$:

| Process | Effective $\sigma_{\mathrm{SR}}$ (fb) | Expected Yield ($139~\mathrm{fb}^{-1}$) |
| :--- | :---: | :---: |
| `WWjj_EW_LL_WW_cmf` | `0.138947` | `19.31` |
| `WWjj_EW_LT_WW_cmf` | `0.440706` | `61.26` |
| `WWjj_EW_TT_WW_cmf` | `0.876101` | `121.78` |
| `WWjj_QCD` | `0.109749` | `15.26` |
| `WZjj_EW` | `0.200662` | `27.89` |
| `WZjj_QCD` | `0.444586` | `61.80` |

---

## 3. Final 5-Fold Benchmark Results (`stats/results_5fold_final.json`)

Evaluated across Folds 0–4 under the Signal-Region effective cross sections above and `pyhf` profile likelihood (`stats/run_5fold_final_benchmark.py`):

| Architecture | EW vs Bkg AUC | LL vs TX AUC | LX vs TT AUC | LL $Z_0$ | LL 95% CL Limit ($\mu$) | LX $Z_0$ | LX 95% CL Limit ($\mu$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense-NN** (32 features, Two-Step) | `0.7962 ± 0.0013` | `0.8324 ± 0.0005` | `0.7810 ± 0.0009` | `1.6158 ± 0.0087` | `1.2428 ± 0.0063` | `4.9200 ± 0.0132` | `0.3492 ± 0.0005` |
| **EventCNN** ($3\times 40\times 40$, Two-Step) | `0.9203 ± 0.0008` | `0.8104 ± 0.0011` | `0.7564 ± 0.0015` | `1.5860 ± 0.0176` | `1.2641 ± 0.0126` | `4.8110 ± 0.0866` | `0.3434 ± 0.0057` |
| **Single-Task ParT 128p** (Two-Step) | `0.9483 ± 0.0007` | `0.8272 ± 0.0022` | `0.7751 ± 0.0009` | `1.7163 ± 0.0177` | `1.1609 ± 0.0104` | `5.3059 ± 0.0289` | `0.3071 ± 0.0015` |
| **Unified Multi-Task ParT 128p** ($u$-mixture) | **`0.9495 ± 0.0009`** | **`0.8276 ± 0.0010`** | **`0.7767 ± 0.0013`** | **`1.7362 ± 0.0199`** | **`1.1496 ± 0.0103`** | **`5.4074 ± 0.0617`** | **`0.3015 ± 0.0033`** |
| **Unified Multi-Task ParT 128p** (raw ref.) | `0.9495 ± 0.0009` | `0.8274 ± 0.0012` | `0.7754 ± 0.0015` | `1.7438 ± 0.0188` | `1.1660 ± 0.0128` | `4.9014 ± 0.1035` | `0.3310 ± 0.0066` |

---

## 4. Production Checkpoints & Configs (Stored on NCTS-Intel, gitignored locally)

* **Dense-NN**: `DNN/results/production_5fold/{ew_vs_bg,pol_ll_vs_lt_tt,pol_ll_lt_vs_tt}/hybrid/fold_{0..4}/checkpoints/best_model.pt`
* **EventCNN**: `CNN/results/production_5fold/{ew_vs_bg,pol_ll_vs_lt_tt,pol_ll_lt_vs_tt}/hybrid/fold_{0..4}/best_model.pt`
* **Single-Task ParT 128p**:
  * Config: `ParT/configs/production_5fold/singletask_ew_vs_bg_eflow_light.yaml` (and `pol_ll_vs_lt_tt`, `pol_ll_lt_vs_tt` variants)
  * Checkpoints: `ParT/results/production_5fold/singletask_*_eflow_light/hybrid/fold_{0..4}/checkpoints/best_model.pt`
* **Unified Multi-Task ParT 128p**:
  * Config: `ParT/configs/production_5fold/unified_part_3class_128p.yaml`
  * Checkpoints: `ParT/results/production_5fold/unified_part_3class_128p/hybrid/fold_{0..4}/checkpoints/best_model.pt`

---

## 5. Reproduction Map (Key Analysis, Stats, and Plotting Code)

| Deliverable | Script / Module | Primary Output |
| :--- | :--- | :--- |
| **Master 5-Fold AUC + pyhf Benchmark** | `stats/run_5fold_final_benchmark.py` | `stats/results_5fold_final.json` |
| **Score Diagnostics & 2D Discriminant Data** | `stats/export_score_diagnostics.py` | `stats/score_diagnostics_5fold.npz`, `stats/score_diagnostics_5fold_summary.json` |
| **Unified ParT 5-Fold Eval (per-fold)** | `stats/run_unified_part_5fold_eval.py` | `stats/results_unified_part_128p_*.json` |
| **EventCNN / Dense-NN / ParT Fit Runners** | `stats/run_{dense_nn,eventcnn,part}_statistical_fit.py` | Individual statistical fit diagnostics |
| **Event Image Displays** | `CNN/plot_event_images.py` | `figures/event_images/pdf/single_event_*.pdf` |
| **EFlow Multiplicity Plots** | `scripts/plot_eflow_multiplicity.py` (local/cluster) | `figures/eflow/*.pdf`, `figures/eflow_multiplicity_*.pdf` |
| **2D Score & Statistical Diagnostic Plots** | `scripts/plot_modular_2d_scores.py`, `scripts/plot_statistical_diagnostics.py` | `figures/` |
| **MC Selection & Cards** | `Sample/Cards/`, `Sample/selection/`, `Sample/MG5_scripts/` | Signal region selection & MG5/Delphes definitions |

---

## 6. Notes & Secondary Exploratory Work in Repo

* `Note/note.tex`: Comprehensive working notes for the Same-Sign $W^\pm W^\pm$ study.
* `Note/same_sign_ww_wrap/`: Paper manuscript drafts and structural outline.
* `Note/atlas_opposite_sign_ww.tex`: Preliminary literature study notes for Opposite-Sign $W^+W^-$ VBS (transition material for the next project phase).
