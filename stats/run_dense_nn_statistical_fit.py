#!/usr/bin/env python3
"""
Standardized Dense-NN Statistical Inference with pyhf
Evaluates Standardized 5-Fold Dense-NN on high-level feature samples,
applies the universal 10-bin tiered conditional quantile binning scheme (2 + 3 + 5 bins),
and executes single-channel pyhf Profile Likelihood Fit on the Asimov dataset with floating
unconstrained normalization nuisance parameter kappa on the non-target EW background.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Resolve repo root and DNN paths
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "DNN"))

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader
import pyarrow.parquet as pq

# Import pyhf and set backend
import pyhf
pyhf.set_backend("numpy")

from DNN.config import PROCESS_WEIGHTS, TASK_DEFINITIONS, SCALE_FN
from DNN.data_loader import get_all_parquet_files, ParquetFoldDataset, PreScaler
from DNN.model import create_model


def unroll_2d_to_1d(scores_ew, scores_pol, weights, ww_edges, pol_edges):
    """Perform nested 2D binning and unroll into a 1D yield array."""
    n_bins_total = sum(len(edges) - 1 for edges in pol_edges)
    hist = np.zeros(n_bins_total)

    x_bins = np.digitize(scores_ew, ww_edges) - 1
    x_bins = np.clip(x_bins, 0, len(ww_edges) - 2)

    bin_offset = 0
    for idx_x in range(len(ww_edges) - 1):
        edges_y = pol_edges[idx_x]
        n_bins_y = len(edges_y) - 1

        mask = (x_bins == idx_x)
        if np.any(mask):
            y_subset = scores_pol[mask]
            w_subset = weights[mask]

            y_bins = np.digitize(y_subset, edges_y) - 1
            y_bins = np.clip(y_bins, 0, n_bins_y - 1)

            for idx_y in range(n_bins_y):
                hist[bin_offset + idx_y] = np.sum(w_subset[y_bins == idx_y])

        bin_offset += n_bins_y

    return hist


FIT_CONFIGS = {
    "LL": {
        "pol_task_name": "PolState_LL_vs_LT_TT",
        "signal_processes": ["WWjj_EW_LL_WW_cmf"],
        "norm_bkg_processes": ["WWjj_EW_LT_WW_cmf", "WWjj_EW_TT_WW_cmf"],
        "signal_name": "Signal_LL",
        "norm_bkg_name": "Background_TX",
        "poi_name": "mu_L",
        "norm_bkg_param": "mu_T",
        "default_pol_dir": "DNN/results/production_5fold/pol_ll_vs_lt_tt/hybrid",
        "ww_edges": [0.0, 0.2, 0.6, 1.0],
        "pol_edges": [
            [0.0, 0.4, 0.7, 1.0],
            [0.0, 0.5, 0.8, 1.0],
            [0.0, 0.4, 0.6, 0.7, 0.8, 1.0]
        ]
    },
    "LL_LT": {
        "pol_task_name": "PolState_LL_LT_vs_TT",
        "signal_processes": ["WWjj_EW_LL_WW_cmf", "WWjj_EW_LT_WW_cmf"],
        "norm_bkg_processes": ["WWjj_EW_TT_WW_cmf"],
        "signal_name": "Signal_LL_LT",
        "norm_bkg_name": "Background_TT",
        "poi_name": "mu_LL_LT",
        "norm_bkg_param": "mu_T",
        "default_pol_dir": "DNN/results/production_5fold/pol_ll_lt_vs_tt/hybrid",
        "ww_edges": [0.0, 0.3, 0.7, 1.0],
        "pol_edges": [
            [0.0, 0.3, 0.7, 1.0],
            [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0],
            [0.0, 0.15, 0.35, 0.45, 0.55, 0.7, 1.0]
        ]
    }
}


def evaluate_dense_nn_scores(
    parquet_dir: str,
    output_dir_ew: str,
    output_dir_pol: str,
    pol_task_name: str,
    i_fold: int = 0,
    device=None,
    lumi: float = 139.0
):
    """
    Evaluate Dense-NN on test split of a specified fold across all processes.
    Returns:
        dict: {process_name: {'scores_ew': array, 'scores_pol': array, 'weights': array}}
    """
    parquet_path = repo_root / parquet_dir
    ew_path = repo_root / output_dir_ew
    pol_path = repo_root / output_dir_pol

    ew_ckpt = ew_path / f"fold_{i_fold}/checkpoints/best_model.pt"
    pol_ckpt = pol_path / f"fold_{i_fold}/checkpoints/best_model.pt"

    if not ew_ckpt.exists():
        raise FileNotFoundError(f"Missing EW checkpoint: {ew_ckpt}")
    if not pol_ckpt.exists():
        raise FileNotFoundError(f"Missing Pol checkpoint: {pol_ckpt}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nEvaluating Dense-NN on Fold {i_fold} test split using device: {device}")
    print(f"EW Model : {ew_ckpt}")
    print(f"Pol Model: {pol_ckpt}")

    # Load EW Model
    model_ew = create_model(n_features=32, hidden_width=128, n_hidden_layers=4, dropout_rate=0.3, init_var_scale=2.952, device=device)
    model_ew.load_state_dict(torch.load(ew_ckpt, map_location=device, weights_only=True))
    model_ew.eval()

    # Load Pol Model
    model_pol = create_model(n_features=32, hidden_width=128, n_hidden_layers=4, dropout_rate=0.3, init_var_scale=2.952, device=device)
    model_pol.load_state_dict(torch.load(pol_ckpt, map_location=device, weights_only=True))
    model_pol.eval()

    files_by_process = get_all_parquet_files(str(parquet_path))
    pre_scaler = PreScaler(SCALE_FN, feature_names=ParquetFoldDataset.FEATURE_COLUMNS)

    results = {}

    for process_name, file_paths in sorted(files_by_process.items()):
        if process_name == "WWjj_EW":
            # Skip inclusive composite process
            continue

        # Check total passed events for process
        n_passed_total = 0
        for fpath in file_paths:
            try:
                n_passed_total += pq.read_metadata(fpath).num_rows
            except Exception as e:
                print(f"Error reading metadata for {fpath}: {e}")

        if n_passed_total <= 0:
            continue

        xsec_fb = PROCESS_WEIGHTS.get(process_name, 0.0)
        expected_total_yield = xsec_fb * lumi

        # Determine task to load
        task_to_load = "EW_vs_Background"
        if (process_name in TASK_DEFINITIONS[pol_task_name]["signal_processes"] or 
            process_name in TASK_DEFINITIONS[pol_task_name]["background_processes"]):
            task_to_load = pol_task_name

        try:
            dataset = ParquetFoldDataset(
                parquet_file_paths=file_paths,
                process_name=process_name,
                i_fold=i_fold,
                fold_type="test",
                task=task_to_load,
                weight_strategy="process",
                pre_scaler=pre_scaler
            )
        except Exception as e:
            print(f"Warning: could not load dataset for {process_name}: {e}")
            continue

        n_test = len(dataset)
        if n_test == 0:
            continue

        # Normalize weights so sum equals full expected physical yield
        event_weight = expected_total_yield / n_test

        loader = DataLoader(dataset, batch_size=256, shuffle=False)

        scores_ew_list = []
        scores_pol_list = []

        with torch.no_grad():
            for batch_features, _, _, _ in loader:
                batch_features = batch_features.to(device)

                logits_ew = model_ew(batch_features).cpu().numpy().squeeze()
                if logits_ew.ndim == 0:
                    logits_ew = np.array([logits_ew])
                probs_ew = 1.0 / (1.0 + np.exp(-logits_ew))

                logits_pol = model_pol(batch_features).cpu().numpy().squeeze()
                if logits_pol.ndim == 0:
                    logits_pol = np.array([logits_pol])
                probs_pol = 1.0 / (1.0 + np.exp(-logits_pol))

                scores_ew_list.append(probs_ew)
                scores_pol_list.append(probs_pol)

        results[process_name] = {
            "scores_ew": np.concatenate(scores_ew_list),
            "scores_pol": np.concatenate(scores_pol_list),
            "weights": np.full(n_test, event_weight)
        }
        print(f"  Processed {process_name:25s}: N_test = {n_test:6d}, total yield = {np.sum(results[process_name]['weights']):.4f}")

    return results


def build_pyhf_workspace(hist_sig, hist_bg_tx, hist_bg_other, sig_name="Signal_LL", bg_tx_name="Background_TX", poi_name="mu_L", norm_bkg_param="mu_T"):
    nominal_bg = hist_bg_tx + hist_bg_other

    workspace_dict = {
        "channels": [
            {
                "name": "single_channel",
                "samples": [
                    {
                        "name": sig_name,
                        "data": list(hist_sig),
                        "modifiers": [
                            {
                                "name": poi_name,
                                "type": "normfactor",
                                "data": None
                            }
                        ]
                    },
                    {
                        "name": bg_tx_name,
                        "data": list(hist_bg_tx),
                        "modifiers": [
                            {
                                "name": norm_bkg_param,
                                "type": "normfactor",
                                "data": None
                            }
                        ]
                    },
                    {
                        "name": "Background_Other",
                        "data": list(hist_bg_other),
                        "modifiers": []
                    }
                ]
            }
        ],
        "measurements": [
            {
                "name": "measurement_name",
                "config": {
                    "poi": poi_name,
                    "parameters": [
                        {
                            "name": poi_name,
                            "bounds": [[0.0, 200.0]],
                            "inits": [1.0]
                        },
                        {
                            "name": norm_bkg_param,
                            "bounds": [[0.0, 20.0]],
                            "inits": [1.0]
                        }
                    ]
                }
            }
        ],
        "observations": [
            {
                "name": "single_channel",
                "data": list(nominal_bg)
            }
        ],
        "version": "1.0.0"
    }
    return workspace_dict


def perform_statistical_fit(workspace_dict, poi_name="mu_L"):
    ws = pyhf.Workspace(workspace_dict)
    model = ws.model()
    obs_data = ws.data(model)

    print("\n--- Model Configuration ---")
    print(f"Parameters: {model.config.par_names}")
    print(f"Suggested bounds: {model.config.suggested_bounds()}")

    # 1. Fit under Background-Only hypothesis (POI = 0) to get Asimov data
    pars_bkg = pyhf.infer.mle.fixed_poi_fit(0.0, obs_data, model)
    print(f"Best-fit parameters under {poi_name}=0: {pars_bkg}")

    asimov_data_0 = model.expected_data(pars_bkg)
    print(f"Background-only Asimov data yields:\n  {asimov_data_0.tolist()}")

    # 2. Get Asimov data under Signal+Background hypothesis (POI = 1)
    poi_idx = model.config.par_order.index(poi_name)
    pars_sig = list(pars_bkg)
    pars_sig[poi_idx] = 1.0
    asimov_data_1 = model.expected_data(pars_sig)
    print(f"Signal+Background Asimov data ({poi_name}=1) yields:\n  {asimov_data_1.tolist()}")

    # 3. Expected Discovery Significance (Z_0) for POI = 1
    print(f"\nCalculating expected discovery significance for {poi_name}=1...")
    p_val_obs, _ = pyhf.infer.hypotest(
        0.0,
        asimov_data_1,
        model,
        test_stat="q0",
        return_expected=True
    )
    Z_0 = stats.norm.isf(p_val_obs)

    # 4. Expected 95% CL Upper Limit on POI
    print(f"Calculating expected 95% CL upper limits on {poi_name}...")
    obs_limit, exp_limits = pyhf.infer.intervals.upper_limits.upper_limit(
        asimov_data_0,
        model
    )

    return float(Z_0), float(obs_limit), [float(x) for x in exp_limits]


def main():
    parser = argparse.ArgumentParser(description="Dense-NN 10-Bin Standardized Statistical Fit with pyhf")
    parser.add_argument("--signal-mode", choices=["LL", "LL_LT"], default="LL", help="Signal mode for fitting: 'LL' or 'LL_LT'")
    parser.add_argument("--output-dir-ew", default="DNN/results/production_5fold/ew_vs_bg/hybrid", help="Directory of 5-fold EW models")
    parser.add_argument("--output-dir-pol", default=None, help="Directory of 5-fold Pol models (defaults to standard path)")
    parser.add_argument("--fold", type=int, default=0, help="Fold index to evaluate (default: 0)")
    parser.add_argument("--lumi", type=float, default=139.0, help="Integrated luminosity in fb^-1 (default: 139.0)")
    parser.add_argument("--output-json", default=None, help="Path to save output JSON")
    args = parser.parse_args()

    cfg = FIT_CONFIGS[args.signal_mode]
    pol_task_name = cfg["pol_task_name"]
    output_dir_pol = args.output_dir_pol if args.output_dir_pol is not None else cfg["default_pol_dir"]

    scores_by_process = evaluate_dense_nn_scores(
        parquet_dir="Sample/Parquet/batch_sr_parquet_mg_sample",
        output_dir_ew=args.output_dir_ew,
        output_dir_pol=output_dir_pol,
        pol_task_name=pol_task_name,
        i_fold=args.fold,
        lumi=args.lumi
    )

    # Categorize events
    sig_ew, sig_pol, sig_w = [], [], []
    tx_ew, tx_pol, tx_w = [], [], []
    other_ew, other_pol, other_w = [], [], []

    for process_name, data in scores_by_process.items():
        if process_name in cfg["signal_processes"]:
            sig_ew.append(data["scores_ew"])
            sig_pol.append(data["scores_pol"])
            sig_w.append(data["weights"])
        elif process_name in cfg["norm_bkg_processes"]:
            tx_ew.append(data["scores_ew"])
            tx_pol.append(data["scores_pol"])
            tx_w.append(data["weights"])
        else:
            other_ew.append(data["scores_ew"])
            other_pol.append(data["scores_pol"])
            other_w.append(data["weights"])

    sig_ew = np.concatenate(sig_ew) if sig_ew else np.array([])
    sig_pol = np.concatenate(sig_pol) if sig_pol else np.array([])
    sig_w = np.concatenate(sig_w) if sig_w else np.array([])

    tx_ew = np.concatenate(tx_ew) if tx_ew else np.array([])
    tx_pol = np.concatenate(tx_pol) if tx_pol else np.array([])
    tx_w = np.concatenate(tx_w) if tx_w else np.array([])

    other_ew = np.concatenate(other_ew) if other_ew else np.array([])
    other_pol = np.concatenate(other_pol) if other_pol else np.array([])
    other_w = np.concatenate(other_w) if other_w else np.array([])

    print(f"\n--- Process Categorization Results (Yields @ {args.lumi} fb^-1) ---")
    print(f"  {cfg['signal_name']} Yield        : {np.sum(sig_w):.4f}")
    print(f"  {cfg['norm_bkg_name']} Yield    : {np.sum(tx_w):.4f}")
    print(f"  Background_Other Yield : {np.sum(other_w):.4f}")

    # Standardized 10-Bin Quantile Binning
    # 2D Binning
    ww_edges = cfg["ww_edges"]
    pol_edges = cfg["pol_edges"]
    hist_sig = unroll_2d_to_1d(sig_ew, sig_pol, sig_w, ww_edges, pol_edges)
    hist_bg_tx = unroll_2d_to_1d(tx_ew, tx_pol, tx_w, ww_edges, pol_edges)
    hist_bg_other = unroll_2d_to_1d(other_ew, other_pol, other_w, ww_edges, pol_edges)

    print(f"\n--- Unrolled 1D Histogram Bin Yields ({len(hist_sig)} bins) ---")
    print(f"  {cfg['signal_name']}        : {hist_sig.round(4).tolist()}")
    print(f"  {cfg['norm_bkg_name']}    : {hist_bg_tx.round(4).tolist()}")
    print(f"  Background_Other : {hist_bg_other.round(4).tolist()}")

    # Build pyhf workspace
    ws_dict = build_pyhf_workspace(
        hist_sig, hist_bg_tx, hist_bg_other,
        sig_name=cfg["signal_name"],
        bg_tx_name=cfg["norm_bkg_name"],
        poi_name=cfg["poi_name"],
        norm_bkg_param=cfg["norm_bkg_param"]
    )

    # Perform statistical fit
    Z_0, obs_limit, exp_limits = perform_statistical_fit(ws_dict, poi_name=cfg["poi_name"])

    arch_name = "Dense-NN (High-level, 32f)"
    print("\n================ STATISTICAL INFERENCE RESULTS ================")
    print(f"Model Architecture                              : {arch_name}")
    print(f"Evaluated Fold                                  : Fold {args.fold}")
    print(f"Signal Mode                                     : {args.signal_mode} ({cfg['poi_name']})")
    print(f"Expected Discovery Significance Z_0 ({cfg['poi_name']}=1)  : {Z_0:.4f} sigma")
    print(f"Median Expected 95% CL Upper Limit on {cfg['poi_name']}   : {exp_limits[2]:.4f}")
    print("Expected 95% CL Upper Limit Bands:")
    print(f"  -2 sigma: {exp_limits[0]:.4f}")
    print(f"  -1 sigma: {exp_limits[1]:.4f}")
    print(f"  +1 sigma: {exp_limits[3]:.4f}")
    print(f"  +2 sigma: {exp_limits[4]:.4f}")
    print("===============================================================")

    # Format for Table 4
    print("\n>>> LaTeX Format for Table 4 <<<")
    print(f"{Z_0:.3f}\\sigma & & {exp_limits[2]:.3f} &")

    if args.output_json:
        out_data = {
            "model": arch_name,
            "fold": args.fold,
            "signal_mode": args.signal_mode,
            "poi_name": cfg["poi_name"],
            "Z_0": Z_0,
            "median_upper_limit": exp_limits[2],
            "upper_limit_bands": {
                "-2sigma": exp_limits[0],
                "-1sigma": exp_limits[1],
                "median": exp_limits[2],
                "+1sigma": exp_limits[3],
                "+2sigma": exp_limits[4],
            },
            "yields": {
                "signal": float(np.sum(sig_w)),
                "norm_bkg": float(np.sum(tx_w)),
                "other_bkg": float(np.sum(other_w))
            },
            "bin_yields": {
                "signal": hist_sig.tolist(),
                "norm_bkg": hist_bg_tx.tolist(),
                "other_bkg": hist_bg_other.tolist()
            }
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)
        print(f"\nSaved detailed statistical results to: {args.output_json}")


if __name__ == "__main__":
    main()
