#!/usr/bin/env python3
"""
ParT (Particle Transformer) Statistical Inference with pyhf
Evaluates Multi-Head (or Single-Task) ParT on low-level constituent samples,
performs 2D (Score_EW, Score_pol) binning and unrolling into a 1D template,
and executes single-channel pyhf Profile Likelihood Fit on Asimov dataset.
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from types import SimpleNamespace

# Resolve repo root
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "ParT"))
sys.path.insert(0, str(repo_root / "DNN"))

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader, TensorDataset
import pyarrow.parquet as pq

# Import pyhf
import pyhf
pyhf.set_backend("numpy")

from DNN.config import PROCESS_WEIGHTS, TASK_DEFINITIONS
from DNN.data_loader import get_all_parquet_files
from ParT.data_loader import ParTFoldDataset
from ParT.model import create_model_from_config


FIT_CONFIGS = {
    "LL": {
        "pol_task_name": "PolState_LL_vs_LT_TT",
        "signal_processes": ["WWjj_EW_LL_WW_cmf"],
        "norm_bkg_processes": ["WWjj_EW_LT_WW_cmf", "WWjj_EW_TT_WW_cmf"],
        "signal_name": "Signal_LL",
        "norm_bkg_name": "Background_TX",
        "poi_name": "mu_L",
        "norm_bkg_param": "mu_T",
        "ww_edges": [0.0, 0.2, 0.6, 1.0],
        "pol_edges": [
            [0.0, 0.4, 0.7, 1.0],               # Bin 1 of EW score
            [0.0, 0.5, 0.8, 1.0],               # Bin 2 of EW score
            [0.0, 0.4, 0.6, 0.7, 0.8, 1.0]      # Bin 3 of EW score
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
        "ww_edges": [0.0, 0.3, 0.7, 1.0],
        "pol_edges": [
            [0.0, 0.3, 0.7, 1.0],
            [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0],
            [0.0, 0.15, 0.35, 0.45, 0.55, 0.7, 1.0]
        ]
    }
}


def load_config_as_namespace(config_path: str) -> SimpleNamespace:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    return SimpleNamespace(**cfg_dict)


def evaluate_part_multihead_scores(
    model,
    parquet_dir: str,
    i_fold: int,
    config: SimpleNamespace,
    device: torch.device,
    signal_mode: str = "LL",
    lumi: float = 139.0,
    score_mode: str = "u_mixture",
):
    """
    Evaluate MultiHead ParT on test split of a specified fold across all processes.
    Returns:
        dict: {process_name: {'scores_ew': array, 'scores_pol': array, 'weights': array}}
    """
    parquet_path = repo_root / parquet_dir
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet dir not found: {parquet_path}")

    files_by_process = get_all_parquet_files(str(parquet_path))
    results = {}

    model.eval()

    num_channels = getattr(config, "num_channels", 3)
    max_particles = getattr(config, "max_particles", 256)
    pt_log_scale = getattr(config, "pt_log_scale", True)

    pol_dim = getattr(model, "score_dim_pol", 1)
    if hasattr(model, "final_layer_pol"):
        pol_dim = model.final_layer_pol.out_features

    print(f"\nEvaluating MultiHead ParT on Fold {i_fold} test split (score_mode={score_mode})...")
    print(f"Device: {device} | Channels: {num_channels} | Max particles: {max_particles} | Pol Dim: {pol_dim}")

    s_ll = PROCESS_WEIGHTS["WWjj_EW_LL_WW_cmf"]
    s_lt = PROCESS_WEIGHTS["WWjj_EW_LT_WW_cmf"]
    s_tt = PROCESS_WEIGHTS["WWjj_EW_TT_WW_cmf"]
    alpha = s_ll / (s_ll + s_lt)
    beta = s_lt / (s_lt + s_tt)

    for process_name, file_paths in sorted(files_by_process.items()):
        if process_name == "WWjj_EW":
            # Skip inclusive composite process to avoid double-counting
            continue

        # Check total passed events across all files for this process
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

        # Load test split for this fold
        task_name = getattr(config, "task", "MultiHead_EW_and_LL_vs_LT_TT")
        try:
            ds = ParTFoldDataset(
                parquet_file_paths=file_paths,
                process_name=process_name,
                i_fold=i_fold,
                fold_type="test",
                task=task_name,
                weight_strategy="hybrid",
                pt_log_scale=pt_log_scale,
                max_particles=max_particles,
                num_channels=num_channels,
            )
        except Exception as e:
            print(f"Warning: could not load dataset for {process_name}: {e}")
            continue

        n_test = len(ds)
        if n_test == 0:
            continue

        # Event weight normalized so that sum(weights) equals the full 139 fb^-1 expected yield
        event_weight = expected_total_yield / n_test

        loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        scores_ew_list = []
        scores_pol_list = []

        with torch.no_grad():
            for batch_features, _, _, _ in loader:
                batch_features = batch_features.to(device)
                logits_ew, logits_pol = model(batch_features)

                probs_ew = torch.sigmoid(logits_ew.squeeze(-1)).cpu().numpy()
                if pol_dim == 3:
                    logits_np = logits_pol.cpu().numpy()
                    exp_l = np.exp(logits_np - np.max(logits_np, axis=-1, keepdims=True))
                    probs_3c = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
                    r_ll, r_lt, r_tt = probs_3c[:, 0], probs_3c[:, 1], probs_3c[:, 2]
                    if score_mode == "u_mixture":
                        if signal_mode == "LL":
                            probs_pol = r_ll / np.maximum(r_ll + beta * r_lt + (1.0 - beta) * r_tt, 1e-12)
                        else:  # LL_LT
                            probs_pol = (alpha * r_ll + (1.0 - alpha) * r_lt) / np.maximum(
                                alpha * r_ll + (1.0 - alpha) * r_lt + r_tt, 1e-12
                            )
                    else:
                        if signal_mode == "LL":
                            probs_pol = r_ll
                        else:  # LL_LT
                            probs_pol = r_ll + r_lt
                else:
                    probs_pol = torch.sigmoid(logits_pol.squeeze(-1)).cpu().numpy()

                scores_ew_list.append(probs_ew)
                scores_pol_list.append(probs_pol)

        scores_ew = np.concatenate(scores_ew_list)
        scores_pol = np.concatenate(scores_pol_list)
        weights = np.full(n_test, event_weight)

        results[process_name] = {
            "scores_ew": scores_ew,
            "scores_pol": scores_pol,
            "weights": weights,
        }
        print(f"  {process_name:28s}: N_test = {n_test:6d} | Yield = {np.sum(weights):8.3f}")

    return results


def evaluate_part_singletask_scores(
    model_ew,
    model_pol,
    parquet_dir: str,
    i_fold: int,
    config: SimpleNamespace,
    device: torch.device,
    lumi: float = 139.0
):
    """
    Evaluate two Single-Task ParT models (EW and Pol) on test split of a specified fold across all processes.
    Returns:
        dict: {process_name: {'scores_ew': array, 'scores_pol': array, 'weights': array}}
    """
    parquet_path = repo_root / parquet_dir
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet dir not found: {parquet_path}")

    files_by_process = get_all_parquet_files(str(parquet_path))
    results = {}

    model_ew.eval()
    model_pol.eval()

    num_channels = getattr(config, "num_channels", 3)
    max_particles = getattr(config, "max_particles", 256)
    pt_log_scale = getattr(config, "pt_log_scale", True)

    print(f"\nEvaluating Single-Task ParT (EW & Pol) on Fold {i_fold} test split...")
    print(f"Device: {device} | Channels: {num_channels} | Max particles: {max_particles}")

    for process_name, file_paths in sorted(files_by_process.items()):
        if process_name == "WWjj_EW":
            continue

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

        try:
            ds = ParTFoldDataset(
                parquet_file_paths=file_paths,
                process_name=process_name,
                i_fold=i_fold,
                fold_type="test",
                task="MultiHead_EW_and_LL_vs_LT_TT",
                weight_strategy="hybrid",
                pt_log_scale=pt_log_scale,
                max_particles=max_particles,
                num_channels=num_channels,
            )
        except Exception as e:
            print(f"Warning: could not load dataset for {process_name}: {e}")
            continue

        n_test = len(ds)
        if n_test == 0:
            continue

        event_weight = expected_total_yield / n_test
        loader = DataLoader(ds, batch_size=getattr(config, "batch_size", 128), shuffle=False, num_workers=2, pin_memory=True)

        scores_ew_list = []
        scores_pol_list = []

        with torch.no_grad():
            for batch_features, _, _, _ in loader:
                batch_features = batch_features.to(device)
                logits_ew = model_ew(batch_features)
                logits_pol = model_pol(batch_features)

                probs_ew = torch.sigmoid(logits_ew.squeeze(-1)).cpu().numpy()
                probs_pol = torch.sigmoid(logits_pol.squeeze(-1)).cpu().numpy()

                scores_ew_list.append(probs_ew)
                scores_pol_list.append(probs_pol)

        scores_ew = np.concatenate(scores_ew_list)
        scores_pol = np.concatenate(scores_pol_list)
        weights = np.full(n_test, event_weight)

        results[process_name] = {
            "scores_ew": scores_ew,
            "scores_pol": scores_pol,
            "weights": weights,
        }
        print(f"  {process_name:28s}: N_test = {n_test:6d} | Yield = {np.sum(weights):8.3f}")

    return results


def unroll_2d_to_1d(scores_ew, scores_pol, weights, ww_edges, pol_edges):
    """
    Perform nested 2D binning and unroll into a 1D yield array.
    """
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
    parser = argparse.ArgumentParser(description="ParT Statistical Inference with pyhf")
    parser.add_argument("--model-type", choices=["multihead", "singletask"], default="multihead", help="Model architecture type: 'multihead' or 'singletask'")
    parser.add_argument("--config", default="ParT/configs/production_5fold/multihead_ll_vs_tx_eflow_light.yaml", help="Path to YAML config")
    parser.add_argument("--model-path", default=None, help="Path to best_model.pt checkpoint (for multihead)")
    parser.add_argument("--model-path-ew", default=None, help="Path to EW single-task best_model.pt")
    parser.add_argument("--model-path-pol", default=None, help="Path to Pol single-task best_model.pt")
    parser.add_argument("--fold", type=int, default=3, help="Fold index to evaluate (default: 3)")
    parser.add_argument("--signal-mode", choices=["LL", "LL_LT"], default="LL", help="Signal mode for fitting")
    parser.add_argument("--binning", choices=["manual"], default="manual", help="Template binning scheme: 'manual' (Active-region unrolled templates)")
    parser.add_argument("--lumi", type=float, default=139.0, help="Integrated luminosity in fb^-1 (default: 139.0)")
    parser.add_argument(
        "--score-mode",
        choices=["u_mixture", "raw"],
        default="u_mixture",
        help="3-class polarization score mapping: 'u_mixture' (Eq. 12-13, default) or 'raw'",
    )
    parser.add_argument("--output-json", default=None, help="Path to save results JSON")
    args = parser.parse_args()

    cfg = FIT_CONFIGS[args.signal_mode]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Model Type: {args.model_type} | Binning: {args.binning}")

    if args.model_type == "multihead":
        config_obj = load_config_as_namespace(args.config)
        if args.model_path is None:
            model_path = Path(f"ParT/results/production_5fold/multihead_ll_vs_tx_eflow_light/hybrid/fold_{args.fold}/checkpoints/best_model.pt")
        else:
            model_path = Path(args.model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {model_path}")

        print(f"Loading MultiHead checkpoint from: {model_path}")
        model = create_model_from_config(config_obj, num_channels=getattr(config_obj, "num_channels", 3))
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint)
        model.to(device)

        scores_by_process = evaluate_part_multihead_scores(
            model=model,
            parquet_dir=config_obj.parquet_dir,
            i_fold=args.fold,
            config=config_obj,
            device=device,
            signal_mode=args.signal_mode,
            lumi=args.lumi,
            score_mode=args.score_mode,
        )
    else:
        # Two-Stage ParT (Light architecture corresponding to Table 1)
        default_dir = Path("ParT/results/20260829_183351_lowlevel_scaling")
        ew_path = Path(args.model_path_ew) if args.model_path_ew else default_dir / "ew_vs_bg/frac_100/hybrid/fold_0/checkpoints/best_model.pt"

        if args.signal_mode == "LL":
            default_pol = default_dir / "pol_ll_vs_lt_tt/frac_100/hybrid/fold_0/checkpoints/best_model.pt"
        else:
            default_pol = default_dir / "pol_ll_lt_vs_tt/frac_100/hybrid/fold_0/checkpoints/best_model.pt"

        pol_path = Path(args.model_path_pol) if args.model_path_pol else default_pol

        if not ew_path.exists():
            raise FileNotFoundError(f"EW checkpoint not found at: {ew_path}")
        if not pol_path.exists():
            raise FileNotFoundError(f"Pol checkpoint not found at: {pol_path}")

        if args.config and Path(args.config).exists():
            single_cfg = load_config_as_namespace(args.config)
            single_cfg.is_multi_head = False
        else:
            # Light config matching Table 1 models
            single_cfg = SimpleNamespace(
                model_structure="ParT_Light",
                interaction_type="eta_phi_dr",
                num_channels=3,
                max_particles=128,
                pt_log_scale=True,
                num_ParAtteBlock=3,
                num_ClassAtteBlock=1,
                num_heads=4,
                embed_dim=64,
                fc_dim=256,
                dropout=0.1,
                is_multi_head=False,
                batch_size=128,
                parquet_dir="Sample/Parquet/batch_lowlevel_constituent_mg_sample",
            )

        print(f"Loading Two-Stage EW checkpoint from: {ew_path}")
        model_ew = create_model_from_config(single_cfg, num_channels=3)
        model_ew.load_state_dict(torch.load(ew_path, map_location=device, weights_only=True))
        model_ew.to(device)

        print(f"Loading Two-Stage Pol checkpoint from: {pol_path}")
        model_pol = create_model_from_config(single_cfg, num_channels=3)
        model_pol.load_state_dict(torch.load(pol_path, map_location=device, weights_only=True))
        model_pol.to(device)

        scores_by_process = evaluate_part_singletask_scores(
            model_ew=model_ew,
            model_pol=model_pol,
            parquet_dir=single_cfg.parquet_dir,
            i_fold=args.fold,
            config=single_cfg,
            device=device,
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

    arch_name = "Two-Head ParT (EFlow, Light)" if args.model_type == "multihead" else "Two-Stage ParT (EFlow, Light)"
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

    # Format for Table 2
    print("\n>>> LaTeX Format for Table 2 <<<")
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
