#!/usr/bin/env python3
"""
Evaluate Unified 3-Class ParT (128p) 5-fold cross-validation models,
perform simultaneous LL (11 bins) and LX (15 bins) Active-Region profile likelihood fits,
and compute 5-fold aggregated statistics (Mean ± Std).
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
from torch.utils.data import DataLoader
import pyarrow.parquet as pq

# Import pyhf
import pyhf
pyhf.set_backend("numpy")

from DNN.config import PROCESS_WEIGHTS
from DNN.data_loader import get_all_parquet_files
from ParT.data_loader import ParTFoldDataset
from ParT.model import create_model_from_config

# Binning specifications matching Table VII of the manuscript
FIT_CONFIGS = {
    "LL": {
        "signal_processes": ["WWjj_EW_LL_WW_cmf"],
        "norm_bkg_processes": ["WWjj_EW_LT_WW_cmf", "WWjj_EW_TT_WW_cmf"],
        "signal_name": "Signal_LL",
        "norm_bkg_name": "Background_TX",
        "poi_name": "mu_L",
        "norm_bkg_param": "mu_T",
        "ww_edges": [0.0, 0.2, 0.6, 1.0],
        "pol_edges": [
            [0.0, 0.4, 0.7, 1.0],               # EW Bin 1 (3 bins)
            [0.0, 0.5, 0.8, 1.0],               # EW Bin 2 (3 bins)
            [0.0, 0.4, 0.6, 0.7, 0.8, 1.0]      # EW Bin 3 (5 bins)
        ]
    },
    "LL_LT": {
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


def evaluate_single_fold_scores(
    model,
    parquet_dir: str,
    i_fold: int,
    config: SimpleNamespace,
    device: torch.device,
    lumi: float = 139.0,
    score_mode: str = "u_mixture",
):
    """
    Evaluates Unified 3-Class ParT on test split of a specified fold.
    Extracts scores_ew, scores_ll, scores_lx simultaneously in a single forward pass.
    """
    parquet_path = repo_root / parquet_dir
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet dir not found: {parquet_path}")

    files_by_process = get_all_parquet_files(str(parquet_path))
    results = {}

    model.eval()
    num_channels = getattr(config, "num_channels", 3)
    max_particles = getattr(config, "max_particles", 128)
    pt_log_scale = getattr(config, "pt_log_scale", True)

    print(f"\n--- Evaluating Unified ParT Fold {i_fold} Test Split (score_mode={score_mode}) ---")
    print(f"Device: {device} | Channels: {num_channels} | Max Particles: {max_particles}")

    s_ll = PROCESS_WEIGHTS["WWjj_EW_LL_WW_cmf"]
    s_lt = PROCESS_WEIGHTS["WWjj_EW_LT_WW_cmf"]
    s_tt = PROCESS_WEIGHTS["WWjj_EW_TT_WW_cmf"]
    alpha = s_ll / (s_ll + s_lt)
    beta = s_lt / (s_lt + s_tt)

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

        event_weight = expected_total_yield / n_test
        loader = DataLoader(ds, batch_size=getattr(config, "batch_size", 256), shuffle=False, num_workers=2, pin_memory=True)

        scores_ew_list = []
        scores_ll_list = []
        scores_lx_list = []

        with torch.no_grad():
            for batch_features, _, _, _ in loader:
                batch_features = batch_features.to(device)
                logits_ew, logits_pol = model(batch_features)

                probs_ew = torch.sigmoid(logits_ew.squeeze(-1)).cpu().numpy()
                logits_np = logits_pol.cpu().numpy()
                exp_l = np.exp(logits_np - np.max(logits_np, axis=-1, keepdims=True))
                probs_3c = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

                r_ll, r_lt, r_tt = probs_3c[:, 0], probs_3c[:, 1], probs_3c[:, 2]
                if score_mode == "u_mixture":
                    probs_ll = r_ll / np.maximum(r_ll + beta * r_lt + (1.0 - beta) * r_tt, 1e-12)
                    probs_lx = (alpha * r_ll + (1.0 - alpha) * r_lt) / np.maximum(
                        alpha * r_ll + (1.0 - alpha) * r_lt + r_tt, 1e-12
                    )
                else:
                    probs_ll = r_ll
                    probs_lx = r_ll + r_lt

                scores_ew_list.append(probs_ew)
                scores_ll_list.append(probs_ll)
                scores_lx_list.append(probs_lx)

        scores_ew = np.concatenate(scores_ew_list)
        scores_ll = np.concatenate(scores_ll_list)
        scores_lx = np.concatenate(scores_lx_list)
        weights = np.full(n_test, event_weight)

        results[process_name] = {
            "scores_ew": scores_ew,
            "scores_ll": scores_ll,
            "scores_lx": scores_lx,
            "weights": weights,
        }
        print(f"  {process_name:28s}: N_test = {n_test:6d} | Yield = {np.sum(weights):8.3f}")

    return results


def unroll_2d_to_1d(scores_ew, scores_pol, weights, ww_edges, pol_edges):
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
                            "bounds": [[0.0, 200.0]],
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

    pars_bkg = pyhf.infer.mle.fixed_poi_fit(0.0, obs_data, model)
    asimov_data_0 = model.expected_data(pars_bkg)

    poi_idx = model.config.par_order.index(poi_name)
    pars_sig = list(pars_bkg)
    pars_sig[poi_idx] = 1.0
    asimov_data_1 = model.expected_data(pars_sig)

    p_val_obs, _ = pyhf.infer.hypotest(
        0.0,
        asimov_data_1,
        model,
        test_stat="q0",
        return_expected=True
    )
    Z_0 = stats.norm.isf(p_val_obs)

    obs_limit, exp_limits = pyhf.infer.intervals.upper_limits.upper_limit(
        asimov_data_0,
        model
    )

    return float(Z_0), float(obs_limit), [float(x) for x in exp_limits]


def run_fit_for_mode(scores_data, mode="LL"):
    cfg = FIT_CONFIGS[mode]
    sig_proc = cfg["signal_processes"]
    tx_proc = cfg["norm_bkg_processes"]

    sig_ew, sig_pol, sig_w = [], [], []
    tx_ew, tx_pol, tx_w = [], [], []
    other_ew, other_pol, other_w = [], [], []

    pol_key = "scores_ll" if mode == "LL" else "scores_lx"

    for proc, pdata in scores_data.items():
        if proc in sig_proc:
            sig_ew.append(pdata["scores_ew"])
            sig_pol.append(pdata[pol_key])
            sig_w.append(pdata["weights"])
        elif proc in tx_proc:
            tx_ew.append(pdata["scores_ew"])
            tx_pol.append(pdata[pol_key])
            tx_w.append(pdata["weights"])
        else:
            other_ew.append(pdata["scores_ew"])
            other_pol.append(pdata[pol_key])
            other_w.append(pdata["weights"])

    sig_ew = np.concatenate(sig_ew) if sig_ew else np.array([])
    sig_pol = np.concatenate(sig_pol) if sig_pol else np.array([])
    sig_w = np.concatenate(sig_w) if sig_w else np.array([])

    tx_ew = np.concatenate(tx_ew) if tx_ew else np.array([])
    tx_pol = np.concatenate(tx_pol) if tx_pol else np.array([])
    tx_w = np.concatenate(tx_w) if tx_w else np.array([])

    other_ew = np.concatenate(other_ew) if other_ew else np.array([])
    other_pol = np.concatenate(other_pol) if other_pol else np.array([])
    other_w = np.concatenate(other_w) if other_w else np.array([])

    hist_sig = unroll_2d_to_1d(sig_ew, sig_pol, sig_w, cfg["ww_edges"], cfg["pol_edges"])
    hist_bg_tx = unroll_2d_to_1d(tx_ew, tx_pol, tx_w, cfg["ww_edges"], cfg["pol_edges"])
    hist_bg_other = unroll_2d_to_1d(other_ew, other_pol, other_w, cfg["ww_edges"], cfg["pol_edges"])

    ws_dict = build_pyhf_workspace(
        hist_sig, hist_bg_tx, hist_bg_other,
        sig_name=cfg["signal_name"],
        bg_tx_name=cfg["norm_bkg_name"],
        poi_name=cfg["poi_name"],
        norm_bkg_param=cfg["norm_bkg_param"]
    )

    Z_0, obs_limit, exp_limits = perform_statistical_fit(ws_dict, poi_name=cfg["poi_name"])
    return {
        "signal_mode": mode,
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate Unified 3-Class ParT 5-Fold Statistical Fits")
    parser.add_argument("--config", default="ParT/configs/production_5fold/unified_part_3class_128p.yaml", help="Path to YAML config")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="Folds to evaluate")
    parser.add_argument("--lumi", type=float, default=139.0, help="Integrated luminosity in fb^-1")
    parser.add_argument(
        "--score-mode",
        choices=["u_mixture", "raw"],
        default="u_mixture",
        help="3-class polarization score mapping: 'u_mixture' (Eq. 12-13, default) or 'raw'",
    )
    parser.add_argument("--output-dir", default="stats", help="Output directory for results")
    args = parser.parse_args()

    config_obj = load_config_as_namespace(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"============================================================")
    print(f" Unified ParT (128p) 5-Fold Statistical Fits Aggregator")
    print(f" Config: {args.config}")
    print(f" Evaluating Folds: {args.folds}")
    print(f" Target Device: {device}")
    print(f"============================================================")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_records = []

    for fold in args.folds:
        ckpt_path = Path(f"ParT/results/production_5fold/unified_part_3class_128p/hybrid/fold_{fold}/checkpoints/best_model.pt")
        if not ckpt_path.exists():
            print(f"❌ Error: Checkpoint for Fold {fold} not found at {ckpt_path}!")
            continue

        print(f"\n>>> Processing Fold {fold} Checkpoint: {ckpt_path}")
        model = create_model_from_config(config_obj, num_channels=getattr(config_obj, "num_channels", 3))
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint)
        model.to(device)

        scores_data = evaluate_single_fold_scores(
            model=model,
            parquet_dir=config_obj.parquet_dir,
            i_fold=fold,
            config=config_obj,
            device=device,
            lumi=args.lumi,
            score_mode=args.score_mode,
        )

        # Run LL fit
        res_ll = run_fit_for_mode(scores_data, mode="LL")
        res_ll["fold"] = fold
        json_ll_path = out_dir / f"results_unified_part_128p_fold{fold}_LL.json"
        with open(json_ll_path, "w", encoding="utf-8") as f:
            json.dump(res_ll, f, indent=2)

        # Run LX fit
        res_lx = run_fit_for_mode(scores_data, mode="LL_LT")
        res_lx["fold"] = fold
        json_lx_path = out_dir / f"results_unified_part_128p_fold{fold}_LX.json"
        with open(json_lx_path, "w", encoding="utf-8") as f:
            json.dump(res_lx, f, indent=2)

        print(f"\n  [Fold {fold} Results]")
        print(f"    LL Mode: Z_0 = {res_ll['Z_0']:.4f} sigma | 95% CL Limit = {res_ll['median_upper_limit']:.4f}")
        print(f"    LX Mode: Z_0 = {res_lx['Z_0']:.4f} sigma | 95% CL Limit = {res_lx['median_upper_limit']:.4f}")

        summary_records.append({
            "fold": fold,
            "ll_Z_0": res_ll["Z_0"],
            "ll_limit": res_ll["median_upper_limit"],
            "lx_Z_0": res_lx["Z_0"],
            "lx_limit": res_lx["median_upper_limit"]
        })

    if not summary_records:
        print("No folds successfully evaluated!")
        return

    # Compute 5-fold aggregation
    ll_z0_list = [r["ll_Z_0"] for r in summary_records]
    ll_lim_list = [r["ll_limit"] for r in summary_records]
    lx_z0_list = [r["lx_Z_0"] for r in summary_records]
    lx_lim_list = [r["lx_limit"] for r in summary_records]

    n_f = len(summary_records)
    agg = {
        "n_folds": n_f,
        "evaluated_folds": [r["fold"] for r in summary_records],
        "LL": {
            "mean_Z_0": float(np.mean(ll_z0_list)),
            "std_Z_0": float(np.std(ll_z0_list, ddof=1)) if n_f > 1 else 0.0,
            "mean_limit": float(np.mean(ll_lim_list)),
            "std_limit": float(np.std(ll_lim_list, ddof=1)) if n_f > 1 else 0.0,
            "values_Z_0": ll_z0_list,
            "values_limit": ll_lim_list
        },
        "LX": {
            "mean_Z_0": float(np.mean(lx_z0_list)),
            "std_Z_0": float(np.std(lx_z0_list, ddof=1)) if n_f > 1 else 0.0,
            "mean_limit": float(np.mean(lx_lim_list)),
            "std_limit": float(np.std(lx_lim_list, ddof=1)) if n_f > 1 else 0.0,
            "values_Z_0": lx_z0_list,
            "values_limit": lx_lim_list
        },
        "per_fold": summary_records
    }

    summary_json_path = out_dir / "results_unified_part_128p_5fold_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    print("\n" + "="*70)
    print(" ⭐ UNIFIED ParT (128p) 5-FOLD MASTER AGGREGATION SUMMARY ⭐")
    print("="*70)
    print(f"{'Fold':<8} | {'LL Z_0 (sigma)':<15} | {'LL Limit':<12} | {'LX Z_0 (sigma)':<15} | {'LX Limit':<12}")
    print("-"*70)
    for r in summary_records:
        print(f"Fold {r['fold']:<3} | {r['ll_Z_0']:<15.4f} | {r['ll_limit']:<12.4f} | {r['lx_Z_0']:<15.4f} | {r['lx_limit']:<12.4f}")
    print("-"*70)
    print(f"Mean ± Std | {agg['LL']['mean_Z_0']:.3f} ± {agg['LL']['std_Z_0']:.3f}    | {agg['LL']['mean_limit']:.3f} ± {agg['LL']['std_limit']:.3f}   | {agg['LX']['mean_Z_0']:.3f} ± {agg['LX']['std_Z_0']:.3f}    | {agg['LX']['mean_limit']:.3f} ± {agg['LX']['std_limit']:.3f}")
    print("="*70)
    print(f"LaTeX Format (LL): {agg['LL']['mean_Z_0']:.3f} \\pm {agg['LL']['std_Z_0']:.3f}\\sigma & & {agg['LL']['mean_limit']:.3f} \\pm {agg['LL']['std_limit']:.3f} &")
    print(f"LaTeX Format (LX): {agg['LX']['mean_Z_0']:.3f} \\pm {agg['LX']['std_Z_0']:.3f}\\sigma & & {agg['LX']['mean_limit']:.3f} \\pm {agg['LX']['std_limit']:.3f} &")
    print(f"Full summary saved to: {summary_json_path}\n")


if __name__ == "__main__":
    main()
