#!/usr/bin/env python3
"""
Phase 0 Comprehensive Benchmark under Thesis 11/15-Bin Profile Likelihood:
Evaluates existing checkpoints across all candidate architectures and scoring rules:
  1. Dense-NN (5-fold)
  2. EventCNN (5-fold)
  3. Single-task ParT 128p (Fold 0)
  4. Multi-task ParT 128p (5-fold): raw (P_LL, P_LX), mixture (u_LL, u_LX), posterior (p_LL, p_LX)
  5. Multi-task ParT 256p (Fold 0): raw (P_LL, P_LX), mixture (u_LL, u_LX), posterior (p_LL, p_LX)
Also checks if Option A effective yields alter results vs current PROCESS_WEIGHTS.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from types import SimpleNamespace

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "DNN"))
sys.path.insert(0, str(repo_root / "CNN"))
sys.path.insert(0, str(repo_root / "ParT"))

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader
import yaml
import pyhf

pyhf.set_backend("numpy")

from DNN.config import PROCESS_WEIGHTS, TASK_DEFINITIONS, SCALE_FN, balance_signal_background_weights
from DNN.data_loader import get_all_parquet_files, ParquetFoldDataset, PreScaler
from DNN.model import create_model as create_dnn_model
from DNN.train import compute_roc_auc
from CNN.model import EventCNN
from CNN.data_loader import CNNFoldDataset
from ParT.data_loader import ParTFoldDataset
from ParT.model import create_model_from_config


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
            [0.0, 0.4, 0.7, 1.0],
            [0.0, 0.5, 0.8, 1.0],
            [0.0, 0.4, 0.6, 0.7, 0.8, 1.0],
        ],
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
            [0.0, 0.15, 0.35, 0.45, 0.55, 0.7, 1.0],
        ],
    },
}

# Option A effective cross sections (fb): AMD 1M sigma_gen * Full 2.11M eps_SR
OPTION_A_WEIGHTS = {
    "WWjj_EW_LL_WW_cmf": 0.6888 * 0.201724,
    "WWjj_EW_LT_WW_cmf": 2.0089 * 0.219377,
    "WWjj_EW_TT_WW_cmf": 3.6384 * 0.240793,
    "WWjj_QCD": 1.6227 * 0.067634,
    "WZjj_EW": 3.9317 * 0.051037,
    "WZjj_QCD": 32.9787 * 0.013481,
}

TARGET_PROCS = {
    "WWjj_EW_LL_WW_cmf",
    "WWjj_EW_LT_WW_cmf",
    "WWjj_EW_TT_WW_cmf",
    "WWjj_QCD",
    "WZjj_EW",
    "WZjj_QCD",
}


def unroll_2d_to_1d(scores_ew, scores_pol, weights, ww_edges, pol_edges):
    n_bins_total = sum(len(edges) - 1 for edges in pol_edges)
    hist = np.zeros(n_bins_total, dtype=np.float64)

    x_bins = np.digitize(scores_ew, ww_edges) - 1
    x_bins = np.clip(x_bins, 0, len(ww_edges) - 2)

    bin_offset = 0
    for idx_x in range(len(ww_edges) - 1):
        edges_y = pol_edges[idx_x]
        n_bins_y = len(edges_y) - 1
        mask = x_bins == idx_x
        if np.any(mask):
            y_subset = scores_pol[mask]
            w_subset = weights[mask]
            y_bins = np.digitize(y_subset, edges_y) - 1
            y_bins = np.clip(y_bins, 0, n_bins_y - 1)
            for idx_y in range(n_bins_y):
                hist[bin_offset + idx_y] = np.sum(w_subset[y_bins == idx_y])
        bin_offset += n_bins_y
    return hist


def perform_fit(hist_sig, hist_bg_tx, hist_bg_other, cfg):
    had_zero_bg = bool(np.any((hist_bg_tx + hist_bg_other) <= 0.0))
    if had_zero_bg:
        # Guard against zero-background bins in pyhf likelihood evaluation
        hist_bg_tx = np.maximum(hist_bg_tx, 1e-6)
        hist_bg_other = np.maximum(hist_bg_other, 1e-6)
        hist_sig = np.maximum(hist_sig, 1e-6)

    nominal_bg = hist_bg_tx + hist_bg_other
    poi_name = cfg["poi_name"]
    norm_bkg_param = cfg["norm_bkg_param"]

    ws_dict = {
        "channels": [
            {
                "name": "single_channel",
                "samples": [
                    {
                        "name": cfg["signal_name"],
                        "data": list(hist_sig),
                        "modifiers": [{"name": poi_name, "type": "normfactor", "data": None}],
                    },
                    {
                        "name": cfg["norm_bkg_name"],
                        "data": list(hist_bg_tx),
                        "modifiers": [{"name": norm_bkg_param, "type": "normfactor", "data": None}],
                    },
                    {
                        "name": "Background_Other",
                        "data": list(hist_bg_other),
                        "modifiers": [],
                    },
                ],
            }
        ],
        "measurements": [
            {
                "name": "measurement_name",
                "config": {
                    "poi": poi_name,
                    "parameters": [
                        {"name": poi_name, "bounds": [[0.0, 200.0]], "inits": [1.0]},
                        {"name": norm_bkg_param, "bounds": [[0.0, 200.0]], "inits": [1.0]},
                    ],
                },
            }
        ],
        "observations": [{"name": "single_channel", "data": list(nominal_bg)}],
        "version": "1.0.0",
    }

    ws = pyhf.Workspace(ws_dict)
    model = ws.model()
    obs_data = ws.data(model)

    pars_bkg = pyhf.infer.mle.fixed_poi_fit(0.0, obs_data, model)
    asimov_data_0 = model.expected_data(pars_bkg)

    poi_idx = model.config.par_order.index(poi_name)
    pars_sig = list(pars_bkg)
    pars_sig[poi_idx] = 1.0
    asimov_data_1 = model.expected_data(pars_sig)

    p_val_obs, _ = pyhf.infer.hypotest(0.0, asimov_data_1, model, test_stat="q0", return_expected=True)
    Z_0 = float(stats.norm.isf(p_val_obs))
    _, exp_limits = pyhf.infer.intervals.upper_limits.upper_limit(asimov_data_0, model)

    return {
        "Z_0": Z_0,
        "median_limit": float(exp_limits[2]),
        "bands": [float(x) for x in exp_limits],
        "had_zero_bg_bin": had_zero_bg,
        "min_bin_sig": float(np.min(hist_sig)),
        "min_bin_bg": float(np.min(hist_bg_tx + hist_bg_other)),
    }


def run_mode_fit(scores_dict, mode, pol_key="scores_pol", weight_map=None, lumi=139.0):
    cfg = FIT_CONFIGS[mode]
    sig_ew, sig_pol, sig_w = [], [], []
    tx_ew, tx_pol, tx_w = [], [], []
    oth_ew, oth_pol, oth_w = [], [], []

    for proc, pdata in scores_dict.items():
        if proc not in TARGET_PROCS:
            continue
        n_test = len(pdata["scores_ew"])
        if weight_map is not None:
            w = np.full(n_test, (weight_map[proc] * lumi) / n_test, dtype=np.float64)
        else:
            w = pdata["weights"]

        if proc in cfg["signal_processes"]:
            sig_ew.append(pdata["scores_ew"])
            sig_pol.append(pdata[pol_key])
            sig_w.append(w)
        elif proc in cfg["norm_bkg_processes"]:
            tx_ew.append(pdata["scores_ew"])
            tx_pol.append(pdata[pol_key])
            tx_w.append(w)
        else:
            oth_ew.append(pdata["scores_ew"])
            oth_pol.append(pdata[pol_key])
            oth_w.append(w)

    h_sig = unroll_2d_to_1d(np.concatenate(sig_ew), np.concatenate(sig_pol), np.concatenate(sig_w), cfg["ww_edges"], cfg["pol_edges"])
    h_tx = unroll_2d_to_1d(np.concatenate(tx_ew), np.concatenate(tx_pol), np.concatenate(tx_w), cfg["ww_edges"], cfg["pol_edges"])
    h_oth = unroll_2d_to_1d(np.concatenate(oth_ew), np.concatenate(oth_pol), np.concatenate(oth_w), cfg["ww_edges"], cfg["pol_edges"])
    return perform_fit(h_sig, h_tx, h_oth, cfg)


def compute_multiclass_aucs(scores_dict, ll_key, lx_key, weight_map=None):
    # Hybrid-balanced ROC-AUC for LL vs TX and LX vs TT on EW samples
    ew_scores, ew_labels, ew_w = [], [], []
    pol_ll_s, pol_ll_y, pol_ll_w = [], [], []
    pol_lx_s, pol_lx_y, pol_lx_w = [], [], []

    w_src = weight_map if weight_map is not None else PROCESS_WEIGHTS
    for proc, pdata in scores_dict.items():
        if proc not in TARGET_PROCS:
            continue
        n = len(pdata["scores_ew"])
        w_evt = np.full(n, w_src[proc] / n, dtype=np.float64)
        ew_scores.append(pdata["scores_ew"])
        ew_labels.append(np.full(n, 1 if proc.startswith("WWjj_EW") else 0, dtype=np.int64))
        ew_w.append(w_evt)

        if proc.startswith("WWjj_EW_"):
            pol_ll_s.append(pdata[ll_key])
            pol_ll_y.append(np.full(n, 1 if proc == "WWjj_EW_LL_WW_cmf" else 0, dtype=np.int64))
            pol_ll_w.append(w_evt)

            pol_lx_s.append(pdata[lx_key])
            pol_lx_y.append(np.full(n, 1 if proc in ("WWjj_EW_LL_WW_cmf", "WWjj_EW_LT_WW_cmf") else 0, dtype=np.int64))
            pol_lx_w.append(w_evt)

    def _auc(s_list, y_list, w_list):
        s = np.concatenate(s_list)
        y = np.concatenate(y_list)
        w = balance_signal_background_weights(y, np.concatenate(w_list))
        # compute_roc_auc takes logits, pass logit(s) safely
        s_clip = np.clip(s, 1e-7, 1.0 - 1e-7)
        logits = np.log(s_clip / (1.0 - s_clip))
        return float(compute_roc_auc(logits, y, w))

    return {
        "ew_auc": _auc(ew_scores, ew_labels, ew_w),
        "ll_auc": _auc(pol_ll_s, pol_ll_y, pol_ll_w),
        "lx_auc": _auc(pol_lx_s, pol_lx_y, pol_lx_w),
    }


def eval_dense_nn(folds, device, lumi=139.0):
    print("\n================ [1] DENSE-NN (5-FOLD) ================")
    parquet_dir = repo_root / "Sample/Parquet/batch_sr_parquet_mg_sample"
    files_by_process = get_all_parquet_files(str(parquet_dir))
    pre_scaler = PreScaler(SCALE_FN, feature_names=ParquetFoldDataset.FEATURE_COLUMNS)

    records = []
    for fold in folds:
        m_ew = create_dnn_model(n_features=32, hidden_width=128, n_hidden_layers=4, dropout_rate=0.3, init_var_scale=2.952, device=device)
        m_ew.load_state_dict(torch.load(repo_root / f"DNN/results/production_5fold/ew_vs_bg/hybrid/fold_{fold}/checkpoints/best_model.pt", map_location=device, weights_only=True))
        m_ew.eval()

        m_ll = create_dnn_model(n_features=32, hidden_width=128, n_hidden_layers=4, dropout_rate=0.3, init_var_scale=2.952, device=device)
        m_ll.load_state_dict(torch.load(repo_root / f"DNN/results/production_5fold/pol_ll_vs_lt_tt/hybrid/fold_{fold}/checkpoints/best_model.pt", map_location=device, weights_only=True))
        m_ll.eval()

        m_lx = create_dnn_model(n_features=32, hidden_width=128, n_hidden_layers=4, dropout_rate=0.3, init_var_scale=2.952, device=device)
        m_lx.load_state_dict(torch.load(repo_root / f"DNN/results/production_5fold/pol_ll_lt_vs_tt/hybrid/fold_{fold}/checkpoints/best_model.pt", map_location=device, weights_only=True))
        m_lx.eval()

        scores_dict = {}
        for proc, file_paths in sorted(files_by_process.items()):
            if proc not in TARGET_PROCS:
                continue
            ds = ParquetFoldDataset(file_paths, proc, i_fold=fold, fold_type="test", task="EW_vs_Background" if not proc.startswith("WWjj_EW_") else "PolState_LL_vs_LT_TT", weight_strategy="process", pre_scaler=pre_scaler)
            loader = DataLoader(ds, batch_size=512, shuffle=False)
            ew_l, ll_l, lx_l = [], [], []
            with torch.no_grad():
                for x, _, _, _ in loader:
                    x = x.to(device)
                    ew_l.append(torch.sigmoid(m_ew(x).squeeze(-1)).cpu().numpy())
                    ll_l.append(torch.sigmoid(m_ll(x).squeeze(-1)).cpu().numpy())
                    lx_l.append(torch.sigmoid(m_lx(x).squeeze(-1)).cpu().numpy())
            n_test = len(ds)
            scores_dict[proc] = {
                "scores_ew": np.concatenate(ew_l),
                "scores_ll": np.concatenate(ll_l),
                "scores_lx": np.concatenate(lx_l),
                "weights": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
            }

        res_ll = run_mode_fit(scores_dict, "LL", pol_key="scores_ll")
        res_lx = run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx")
        rec = {"fold": fold, "LL": res_ll, "LX": res_lx}
        if fold == 0:
            rec["LL_optA"] = run_mode_fit(scores_dict, "LL", pol_key="scores_ll", weight_map=OPTION_A_WEIGHTS)
            rec["LX_optA"] = run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx", weight_map=OPTION_A_WEIGHTS)
        records.append(rec)
        print(f"  Fold {fold} | LL: Z0={res_ll['Z_0']:.4f} lim={res_ll['median_limit']:.4f} | LX: Z0={res_lx['Z_0']:.4f} lim={res_lx['median_limit']:.4f}")
    return summarize_records("Dense-NN", records)


def eval_eventcnn(folds, device, lumi=139.0):
    print("\n================ [2] EVENTCNN (5-FOLD) ================")
    parquet_dir = repo_root / "Sample/Parquet/batch_lowlevel_constituent_mg_sample"
    files_by_process = get_all_parquet_files(str(parquet_dir))

    records = []
    for fold in folds:
        m_ew = EventCNN(in_channels=3, n_filters=64, dense_hidden_dim=128, dropout_rate=0.1).to(device)
        c_ew = torch.load(repo_root / f"CNN/results/production_5fold/ew_vs_bg/hybrid/fold_{fold}/best_model.pt", map_location=device, weights_only=False)
        m_ew.load_state_dict(c_ew["model_state_dict"] if "model_state_dict" in c_ew else c_ew)
        m_ew.eval()

        m_ll = EventCNN(in_channels=3, n_filters=64, dense_hidden_dim=128, dropout_rate=0.1).to(device)
        c_ll = torch.load(repo_root / f"CNN/results/production_5fold/pol_ll_vs_lt_tt/hybrid/fold_{fold}/best_model.pt", map_location=device, weights_only=False)
        m_ll.load_state_dict(c_ll["model_state_dict"] if "model_state_dict" in c_ll else c_ll)
        m_ll.eval()

        m_lx = EventCNN(in_channels=3, n_filters=64, dense_hidden_dim=128, dropout_rate=0.1).to(device)
        c_lx = torch.load(repo_root / f"CNN/results/production_5fold/pol_ll_lt_vs_tt/hybrid/fold_{fold}/best_model.pt", map_location=device, weights_only=False)
        m_lx.load_state_dict(c_lx["model_state_dict"] if "model_state_dict" in c_lx else c_lx)
        m_lx.eval()

        scores_dict = {}
        for proc, file_paths in sorted(files_by_process.items()):
            if proc not in TARGET_PROCS:
                continue
            ds = CNNFoldDataset(file_paths, proc, i_fold=fold, fold_type="test", task="EW_vs_Background" if not proc.startswith("WWjj_EW_") else "PolState_LL_vs_LT_TT", weight_strategy="hybrid", res=40, normalize_per_event=False, clean_duplicates=True, dataset_fraction=1.0, dataset_seed=42)
            loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
            ew_l, ll_l, lx_l = [], [], []
            with torch.no_grad():
                for imgs, _, _, _ in loader:
                    imgs = imgs.to(device)
                    ew_l.append(torch.sigmoid(m_ew(imgs).squeeze(-1)).cpu().numpy())
                    ll_l.append(torch.sigmoid(m_ll(imgs).squeeze(-1)).cpu().numpy())
                    lx_l.append(torch.sigmoid(m_lx(imgs).squeeze(-1)).cpu().numpy())
            n_test = len(ds)
            scores_dict[proc] = {
                "scores_ew": np.concatenate(ew_l),
                "scores_ll": np.concatenate(ll_l),
                "scores_lx": np.concatenate(lx_l),
                "weights": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
            }

        res_ll = run_mode_fit(scores_dict, "LL", pol_key="scores_ll")
        res_lx = run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx")
        rec = {"fold": fold, "LL": res_ll, "LX": res_lx}
        if fold == 0:
            rec["LL_optA"] = run_mode_fit(scores_dict, "LL", pol_key="scores_ll", weight_map=OPTION_A_WEIGHTS)
            rec["LX_optA"] = run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx", weight_map=OPTION_A_WEIGHTS)
        records.append(rec)
        print(f"  Fold {fold} | LL: Z0={res_ll['Z_0']:.4f} lim={res_ll['median_limit']:.4f} | LX: Z0={res_lx['Z_0']:.4f} lim={res_lx['median_limit']:.4f}")
    return summarize_records("EventCNN", records)


def eval_singletask_part(device, lumi=139.0):
    print("\n================ [3] SINGLE-TASK ParT 128p (FOLD 0) ================")
    with open(repo_root / "ParT/configs/production_5fold/singletask_ew_vs_bg_eflow_light.yaml") as f:
        cfg_obj = SimpleNamespace(**yaml.safe_load(f))
    parquet_dir = repo_root / cfg_obj.parquet_dir
    files_by_process = get_all_parquet_files(str(parquet_dir))

    m_ew = create_model_from_config(cfg_obj, num_channels=cfg_obj.num_channels).to(device)
    m_ew.load_state_dict(torch.load(repo_root / "ParT/results/production_5fold/singletask_ew_vs_bg_eflow_light/hybrid/fold_0/checkpoints/best_model.pt", map_location=device, weights_only=True))
    m_ew.eval()

    m_ll = create_model_from_config(cfg_obj, num_channels=cfg_obj.num_channels).to(device)
    m_ll.load_state_dict(torch.load(repo_root / "ParT/results/production_5fold/singletask_pol_ll_vs_lt_tt_eflow_light/hybrid/fold_0/checkpoints/best_model.pt", map_location=device, weights_only=True))
    m_ll.eval()

    m_lx = create_model_from_config(cfg_obj, num_channels=cfg_obj.num_channels).to(device)
    m_lx.load_state_dict(torch.load(repo_root / "ParT/results/production_5fold/singletask_pol_ll_lt_vs_tt_eflow_light/hybrid/fold_0/checkpoints/best_model.pt", map_location=device, weights_only=True))
    m_lx.eval()

    scores_dict = {}
    for proc, file_paths in sorted(files_by_process.items()):
        if proc not in TARGET_PROCS:
            continue
        ds = ParTFoldDataset(file_paths, proc, i_fold=0, fold_type="test", task="MultiHead_EW_and_Pol_3Class", weight_strategy="hybrid", pt_log_scale=True, max_particles=128, num_channels=3)
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        ew_l, ll_l, lx_l = [], [], []
        with torch.no_grad():
            for x, _, _, _ in loader:
                x = x.to(device)
                ew_l.append(torch.sigmoid(m_ew(x).squeeze(-1)).cpu().numpy())
                ll_l.append(torch.sigmoid(m_ll(x).squeeze(-1)).cpu().numpy())
                lx_l.append(torch.sigmoid(m_lx(x).squeeze(-1)).cpu().numpy())
        n_test = len(ds)
        scores_dict[proc] = {
            "scores_ew": np.concatenate(ew_l),
            "scores_ll": np.concatenate(ll_l),
            "scores_lx": np.concatenate(lx_l),
            "weights": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
        }

    res_ll = run_mode_fit(scores_dict, "LL", pol_key="scores_ll")
    res_lx = run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx")
    rec = {
        "fold": 0,
        "LL": res_ll,
        "LX": res_lx,
        "LL_optA": run_mode_fit(scores_dict, "LL", pol_key="scores_ll", weight_map=OPTION_A_WEIGHTS),
        "LX_optA": run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx", weight_map=OPTION_A_WEIGHTS),
    }
    print(f"  Fold 0 | LL: Z0={res_ll['Z_0']:.4f} lim={res_ll['median_limit']:.4f} | LX: Z0={res_lx['Z_0']:.4f} lim={res_lx['median_limit']:.4f}")
    return summarize_records("Single-task ParT 128p", [rec])


def eval_unified_part(config_path, ckpt_base_dir, folds, tag, device, lumi=139.0):
    print(f"\n================ {tag} (Folds {folds}) ================")
    with open(repo_root / config_path) as f:
        cfg_obj = SimpleNamespace(**yaml.safe_load(f))
    parquet_dir = repo_root / cfg_obj.parquet_dir
    files_by_process = get_all_parquet_files(str(parquet_dir))

    # Binary likelihood-ratio mixture coefficients from selected SR cross sections
    s_ll = PROCESS_WEIGHTS["WWjj_EW_LL_WW_cmf"]
    s_lt = PROCESS_WEIGHTS["WWjj_EW_LT_WW_cmf"]
    s_tt = PROCESS_WEIGHTS["WWjj_EW_TT_WW_cmf"]
    alpha = s_ll / (s_ll + s_lt)
    beta = s_lt / (s_lt + s_tt)
    s_tot = s_ll + s_lt + s_tt
    pi_ll, pi_lt, pi_tt = s_ll / s_tot, s_lt / s_tot, s_tt / s_tot

    raw_recs, u_recs, p_recs = [], [], []
    auc_recs = {"raw": [], "u": [], "p": []}

    for fold in folds:
        ckpt_path = repo_root / ckpt_base_dir / f"fold_{fold}/checkpoints/best_model.pt"
        model = create_model_from_config(cfg_obj, num_channels=cfg_obj.num_channels).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()

        scores_dict = {}
        for proc, file_paths in sorted(files_by_process.items()):
            if proc not in TARGET_PROCS:
                continue
            ds = ParTFoldDataset(file_paths, proc, i_fold=fold, fold_type="test", task=cfg_obj.task, weight_strategy="hybrid", pt_log_scale=cfg_obj.pt_log_scale, max_particles=cfg_obj.max_particles, num_channels=cfg_obj.num_channels)
            loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
            ew_l, p3_l = [], []
            with torch.no_grad():
                for x, _, _, _ in loader:
                    x = x.to(device)
                    l_ew, l_pol = model(x)
                    ew_l.append(torch.sigmoid(l_ew.squeeze(-1)).cpu().numpy())
                    p3_l.append(torch.softmax(l_pol, dim=-1).cpu().numpy())
            probs_ew = np.concatenate(ew_l)
            r = np.concatenate(p3_l)
            r_ll, r_lt, r_tt = r[:, 0], r[:, 1], r[:, 2]

            # 1. Raw scores
            raw_ll = r_ll
            raw_lx = r_ll + r_lt
            # 2. Eq. (12)-(13) in main.tex: u_LL, u_LX
            u_ll = r_ll / np.maximum(r_ll + beta * r_lt + (1.0 - beta) * r_tt, 1e-12)
            u_lx = (alpha * r_ll + (1.0 - alpha) * r_lt) / np.maximum(alpha * r_ll + (1.0 - alpha) * r_lt + r_tt, 1e-12)
            # 3. Full 3-class Bayesian posterior reweighting
            denom_p = np.maximum(pi_ll * r_ll + pi_lt * r_lt + pi_tt * r_tt, 1e-12)
            p_ll = (pi_ll * r_ll) / denom_p
            p_lx = (pi_ll * r_ll + pi_lt * r_lt) / denom_p

            n_test = len(ds)
            scores_dict[proc] = {
                "scores_ew": probs_ew,
                "raw_ll": raw_ll, "raw_lx": raw_lx,
                "u_ll": u_ll, "u_lx": u_lx,
                "p_ll": p_ll, "p_lx": p_lx,
                "weights": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
            }

        for scheme, ll_k, lx_k, target_list in [
            ("raw", "raw_ll", "raw_lx", raw_recs),
            ("u", "u_ll", "u_lx", u_recs),
            ("p", "p_ll", "p_lx", p_recs),
        ]:
            r_ll = run_mode_fit(scores_dict, "LL", pol_key=ll_k)
            r_lx = run_mode_fit(scores_dict, "LL_LT", pol_key=lx_k)
            rec = {"fold": fold, "LL": r_ll, "LX": r_lx}
            if fold == 0:
                rec["LL_optA"] = run_mode_fit(scores_dict, "LL", pol_key=ll_k, weight_map=OPTION_A_WEIGHTS)
                rec["LX_optA"] = run_mode_fit(scores_dict, "LL_LT", pol_key=lx_k, weight_map=OPTION_A_WEIGHTS)
            target_list.append(rec)
            auc_recs[scheme].append(compute_multiclass_aucs(scores_dict, ll_k, lx_k))

        print(f"  Fold {fold} | Raw  : LL {raw_recs[-1]['LL']['Z_0']:.4f} ({raw_recs[-1]['LL']['median_limit']:.4f}) | LX {raw_recs[-1]['LX']['Z_0']:.4f} ({raw_recs[-1]['LX']['median_limit']:.4f})")
        print(f"         | u_mix: LL {u_recs[-1]['LL']['Z_0']:.4f} ({u_recs[-1]['LL']['median_limit']:.4f}) | LX {u_recs[-1]['LX']['Z_0']:.4f} ({u_recs[-1]['LX']['median_limit']:.4f})")
        print(f"         | p_bay: LL {p_recs[-1]['LL']['Z_0']:.4f} ({p_recs[-1]['LL']['median_limit']:.4f}) | LX {p_recs[-1]['LX']['Z_0']:.4f} ({p_recs[-1]['LX']['median_limit']:.4f})")

    out = {
        "raw": summarize_records(f"{tag} [raw]", raw_recs),
        "u_mixture": summarize_records(f"{tag} [u_LL/u_LX]", u_recs),
        "p_posterior": summarize_records(f"{tag} [p_LL/p_LX]", p_recs),
        "aucs": {},
    }
    for scheme, alist in auc_recs.items():
        n = len(alist)
        out["aucs"][scheme] = {
            k: {
                "mean": float(np.mean([a[k] for a in alist])),
                "std": float(np.std([a[k] for a in alist], ddof=1)) if n > 1 else 0.0,
            }
            for k in ["ew_auc", "ll_auc", "lx_auc"]
        }
    return out


def summarize_records(name, records):
    n = len(records)
    ll_z = [r["LL"]["Z_0"] for r in records]
    ll_l = [r["LL"]["median_limit"] for r in records]
    lx_z = [r["LX"]["Z_0"] for r in records]
    lx_l = [r["LX"]["median_limit"] for r in records]
    summary = {
        "name": name,
        "n_folds": n,
        "LL_Z0_mean": float(np.mean(ll_z)),
        "LL_Z0_std": float(np.std(ll_z, ddof=1)) if n > 1 else 0.0,
        "LL_lim_mean": float(np.mean(ll_l)),
        "LL_lim_std": float(np.std(ll_l, ddof=1)) if n > 1 else 0.0,
        "LX_Z0_mean": float(np.mean(lx_z)),
        "LX_Z0_std": float(np.std(lx_z, ddof=1)) if n > 1 else 0.0,
        "LX_lim_mean": float(np.mean(lx_l)),
        "LX_lim_std": float(np.std(lx_l, ddof=1)) if n > 1 else 0.0,
        "per_fold": records,
    }
    print(f"  => {name} (n={n}): LL = {summary['LL_Z0_mean']:.4f} +/- {summary['LL_Z0_std']:.4f} (lim {summary['LL_lim_mean']:.4f} +/- {summary['LL_lim_std']:.4f}) | LX = {summary['LX_Z0_mean']:.4f} +/- {summary['LX_Z0_std']:.4f} (lim {summary['LX_lim_mean']:.4f} +/- {summary['LX_lim_std']:.4f})")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dense", "cnn", "singletask_128p", "unified_128p", "unified_256p"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output-json", default="stats/results_phase0_benchmark.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 0 Benchmark started on device={device}, models={args.models}, folds={args.folds}", flush=True)

    out_path = repo_root / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_out = {"device": str(device), "results": {}}

    def _save_progress():
        all_out["elapsed_sec"] = round(time.time() - t0, 2)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)

    if "dense" in args.models:
        all_out["results"]["dense_nn"] = eval_dense_nn(args.folds, device)
        _save_progress()
    if "cnn" in args.models:
        all_out["results"]["eventcnn"] = eval_eventcnn(args.folds, device)
        _save_progress()
    if "singletask_128p" in args.models:
        all_out["results"]["singletask_part_128p_f0"] = eval_singletask_part(device)
        _save_progress()
    if "unified_128p" in args.models:
        all_out["results"]["unified_part_128p"] = eval_unified_part(
            "ParT/configs/production_5fold/unified_part_3class_128p.yaml",
            "ParT/results/production_5fold/unified_part_3class_128p/hybrid",
            args.folds,
            "[4] UNIFIED ParT 128p",
            device,
        )
        _save_progress()
    if "unified_256p" in args.models:
        all_out["results"]["unified_part_256p_f0"] = eval_unified_part(
            "ParT/configs/production_5fold/unified_part_3class_256p.yaml",
            "ParT/results/production_5fold/unified_part_3class_256p/hybrid",
            [0],
            "[5] UNIFIED ParT 256p",
            device,
        )
        _save_progress()

    print(f"\nPhase 0 complete in {all_out['elapsed_sec']}s. Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
