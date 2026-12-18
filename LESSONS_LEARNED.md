# Lessons Learned (`longitudinal_W`)

Distilled physics, machine learning, statistical inference, and HPC engineering takeaways to carry forward into the next VBS / diboson project.

---

## 1. Physics & ML Representation Insights

1. **The Dual Representation Dilemma (Why ParT Beats Dense-NN and EventCNN)**:
   * **EW vs. QCD Background Isolation** is governed by **color-flow soft hadronic radiation** across the whole event (rapidity gap vs. central jet activity). Hand-crafted high-level features (Dense-NN, 32 features) drop this global soft radiation, capping EW vs. Bkg AUC around `0.796`.
   * **Polarization Separation ($W_{\mathrm{L}}W_{\mathrm{L}}$ vs. $W_{\mathrm{L}}W_{\mathrm{T}}$ / $W_{\mathrm{T}}W_{\mathrm{T}}$)** shares nearly identical constituent multiplicities and relies on fine decay-angle kinematics. Pixelized 2D calorimeter grids (EventCNN, $3\times 40\times 40$) smear fine angular resolution, hurting polarization AUC (`0.810` vs. Dense-NN `0.832`).
   * **Particle Transformer (ParT, 128 EFlow constituents)** combines uncompressed detector-level constituents with continuous pairwise geometric attention biases ($U_{ij}$), winning on **both** fronts simultaneously (`EW AUC ~ 0.950`, `LL AUC ~ 0.828`).
2. **Unified Multi-Task ParT with Masked Joint Loss**:
   * Traditional two-step classification requires training 3 separate models per fold (15 large trainings for 5-fold CV) and fragments the decision space.
   * A single shared ParT backbone with an EW-vs-Bkg head + a 3-class polarization head trained via **Masked Joint Loss** (indicator mask $\mathbb{I}_{\text{is EW}}$ on the polarization loss, task balance $\lambda = 0.35$) saves **67% of GPU training compute**, avoids negative transfer (actually outperforming single-task ParT across all 3 AUCs), and naturally yields a correlated 2D discriminant $(O_{\mathrm{EW}}, O_{\mathrm{pol}})$ for `pyhf`.
3. **128 Constituents Is the Sweet Spot**:
   * Truncating to `max_particles = 128` EFlow constituents captures the full discriminative physics while keeping memory and training speed practical on L40S / A6000 GPUs (256p gives negligible gain at much higher cost).
4. **Weighting & Cross-Validation Discipline**:
   * Use `hybrid` sample weighting during training (`DNN/config.py`) while always evaluating `pyhf` profile likelihood with exact physical event weights $(\sigma_{\mathrm{SR}} \cdot \mathcal{L}) / N_{\mathrm{test}}$ on held-out test folds.
   * Always run full 5-fold cross-validation (`folds 0..4`) to report `mean ± std` and catch single-fold variance before making architecture decisions.

---

## 2. Statistical Inference (`pyhf`) Insights

1. **Unconstrained Transverse Normalization ($\mu_{\mathrm{T}}$)**:
   * Leaving the transverse polarization normalization free in the profile likelihood absorbs overall theoretical/scale shifts cleanly while isolating the longitudinal signal strength $\mu_{\mathrm{L}}$ (or $\mu_{\mathrm{LL}}$).
2. **Reporting Sensitivity Effectively**:
   * Expressing ML gains as **effective integrated luminosity gain** $\mathcal{L}_{\mathrm{eff}}/\mathcal{L}_{\mathrm{nom}} = (Z/Z_0)^2$ (`+26%` to `+31%` over baseline) communicates experimental impact far more clearly than raw AUC deltas alone.
3. **Discriminant Parameterization Matters**:
   * Compare `u_mixture` vs. `raw` vs. `p_posterior` in `pyhf` 2D binning—posterior transforms can distort tail bins (`p_posterior` degraded `LL Z_0` to `1.19` whereas `u_mixture` achieved `1.74` and `LX Z_0 = 5.41`). Always verify binned score diagnostics (`export_score_diagnostics.py`).

---

## 3. Monte Carlo & HPC Engineering Pitfalls Avoided

1. **MG5 / Pythia8 / Delphes Version Lock**:
   * On NCTS-AMD (and aligned on Intel), lock to **`MG5_aMC_v3_7_0` + Pythia 8.312 + `$CONDA_PREFIX/bin/DelphesHepMC2`** (avoids MG5 3.5.4 XML incompatibilities and reads `.hepmc.gz` natively).
   * Always delete uncompressed `.hepmc` files (10–20 GB each) inside the PBS script immediately after verifying a valid `.root` output.
2. **NCTS-Intel Disk Split Trap**:
   * `/data05-4` is only mounted on the login node and broken/missing on compute & GPU nodes. **Only `/datagpunas-1` is uniformly mounted across all Intel nodes.**
   * Keep `/home` clean (near 100% quota); store Conda envs and caches under `/datagpunas-1/fyhsieh/conda/`.
3. **NCTS-AMD Node Blacklist**:
   * `amd01` lacks the `/amd05-1` NFS mount—always target `amd02`, `amd03`, `amd04`, or `amd05`.
4. **NCTS-Intel PBS GPU Quirk**:
   * **Never specify `:gpus=1` or `ngpus=1` in `qsub`** (PBS GPU accounting disagrees with physical GPUs). Always explicitly request the node (`-l nodes=gpuserver05:ppn=08`) and pin `CUDA_VISIBLE_DEVICES`.
   * Node priority: `gpuserver05`/`06` (L40S 48 GB) → `gpuserver03`/`04` (RTX A6000 48 GB) → `gpuserver01`/`02` (Quadro RTX 6000 24 GB).
5. **Workflow & Version Control Hygiene**:
   * Never run long training jobs inside the lightweight file-queue Worker; submit independent PBS `qsub` jobs so local machines can sleep/disconnect freely.
   * Keep reusable cluster/AI tooling out of research Git repos (store in `/Users/Yang/hep-agent-toolkit/` and generate gitignored `.hpc_tools/` per project).
   * Use Git feature/experiment branches (`exp/...`) + Squash Merge to keep `main` clean while committing frequently across devices.
