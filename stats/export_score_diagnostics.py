#!/usr/bin/env python3
"""
Export 5-fold averaged score distributions, 2D heatmaps, 1D slices,
and unrolled 11/15-bin yields for Dense-NN, EventCNN, Single-task ParT (128p),
and Multi-task ParT (128p).

Outputs:
  - stats/score_diagnostics_5fold.npz
  - stats/score_diagnostics_5fold_summary.json
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "DNN"))
sys.path.insert(0, str(repo_root / "CNN"))
sys.path.insert(0, str(repo_root / "ParT"))

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from DNN.config import PROCESS_WEIGHTS, SCALE_FN
from DNN.data_loader import get_all_parquet_files, ParquetFoldDataset, PreScaler
from DNN.model import create_model as create_dnn_model
from CNN.model import EventCNN
from CNN.data_loader import CNNFoldDataset
from ParT.data_loader import ParTFoldDataset
from ParT.model import create_model_from_config
from stats.run_phase0_benchmark import FIT_CONFIGS, TARGET_PROCS, unroll_2d_to_1d
from stats.run_5fold_final_benchmark import _load_ckpt_weights


PROCS_ORDERED = [
    "WWjj_EW_LL_WW_cmf",
    "WWjj_EW_LT_WW_cmf",
    "WWjj_EW_TT_WW_cmf",
    "WWjj_QCD",
    "WZjj_EW",
    "WZjj_QCD",
]
EW_PROCS = ["WWjj_EW_LL_WW_cmf", "WWjj_EW_LT_WW_cmf", "WWjj_EW_TT_WW_cmf"]
BKG_PROCS = ["WWjj_QCD", "WZjj_EW", "WZjj_QCD"]

N_BINS_1D = 50
N_BINS_2D = 50


def _bin_1d(vals, weights, n_bins=N_BINS_1D):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    h, _ = np.histogram(np.clip(vals, 0.0, 1.0 - 1e-12), bins=edges, weights=weights)
    return h.astype(np.float64)


def _bin_2d(ew_vals, pol_vals, weights, n_bins=N_BINS_2D):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    h, _, _ = np.histogram2d(
        np.clip(ew_vals, 0.0, 1.0 - 1e-12),
        np.clip(pol_vals, 0.0, 1.0 - 1e-12),
        bins=[edges, edges],
        weights=weights,
    )
    return h.astype(np.float64)


def _collect_three_binary_scores(files_by_process, dataset_fn, model_loader_fn, fold, device, batch_size, lumi):
    m_ew, m_ll, m_lx = model_loader_fn(fold, device)
    scores_dict = {}
    for proc in PROCS_ORDERED:
        file_paths = files_by_process[proc]
        ds = dataset_fn(file_paths, proc, fold)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )
        ew_l, ll_l, lx_l = [], [], []
        with torch.no_grad():
            for x, _, _, _ in loader:
                x = x.to(device)
                ew_l.append(torch.sigmoid(m_ew(x).squeeze(-1)).cpu().numpy())
                ll_l.append(torch.sigmoid(m_ll(x).squeeze(-1)).cpu().numpy())
                lx_l.append(torch.sigmoid(m_lx(x).squeeze(-1)).cpu().numpy())
        n_test = len(ds)
        scores_dict[proc] = {
            "ew": np.concatenate(ew_l),
            "ll": np.concatenate(ll_l),
            "lx": np.concatenate(lx_l),
            "w": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
        }
    return scores_dict


def _collect_unified_part_scores(files_by_process, cfg_obj, ckpt_base_dir, fold, device, lumi):
    s_ll = PROCESS_WEIGHTS["WWjj_EW_LL_WW_cmf"]
    s_lt = PROCESS_WEIGHTS["WWjj_EW_LT_WW_cmf"]
    s_tt = PROCESS_WEIGHTS["WWjj_EW_TT_WW_cmf"]
    alpha = s_ll / (s_ll + s_lt)
    beta = s_lt / (s_lt + s_tt)

    ckpt_path = repo_root / ckpt_base_dir / f"fold_{fold}/checkpoints/best_model.pt"
    model = create_model_from_config(cfg_obj, num_channels=cfg_obj.num_channels).to(device)
    model.load_state_dict(_load_ckpt_weights(ckpt_path, device))
    model.eval()

    scores_dict = {}
    for proc in PROCS_ORDERED:
        file_paths = files_by_process[proc]
        ds = ParTFoldDataset(
            file_paths,
            proc,
            i_fold=fold,
            fold_type="test",
            task=cfg_obj.task,
            weight_strategy="hybrid",
            pt_log_scale=cfg_obj.pt_log_scale,
            max_particles=cfg_obj.max_particles,
            num_channels=cfg_obj.num_channels,
        )
        loader = DataLoader(
            ds,
            batch_size=256,
            shuffle=False,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )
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
        u_ll = r_ll / np.maximum(r_ll + beta * r_lt + (1.0 - beta) * r_tt, 1e-12)
        u_lx = (alpha * r_ll + (1.0 - alpha) * r_lt) / np.maximum(alpha * r_ll + (1.0 - alpha) * r_lt + r_tt, 1e-12)
        n_test = len(ds)
        scores_dict[proc] = {
            "ew": probs_ew,
            "ll": u_ll,
            "lx": u_lx,
            "raw_ll": r_ll,
            "raw_lx": r_ll + r_lt,
            "w": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
        }
    return scores_dict


def _extract_fold_histograms(scores_dict):
    """Compute 2D heatmaps, 1D slice histograms, and 11/15-bin yields for one fold."""
    out = {}
    for proc in PROCS_ORDERED:
        d = scores_dict[proc]
        ew, ll, lx, w = d["ew"], d["ll"], d["lx"], d["w"]

        # 1D EW score
        out[f"ew1d_{proc}"] = _bin_1d(ew, w)

        # 2D heatmaps (LL and LX)
        out[f"h2d_ll_{proc}"] = _bin_2d(ew, ll, w)
        out[f"h2d_lx_{proc}"] = _bin_2d(ew, lx, w)

        # 1D pol histograms across D slices matching FIT_CONFIGS
        ll_cuts = FIT_CONFIGS["LL"]["ww_edges"]      # [0.0, 0.2, 0.6, 1.0]
        lx_cuts = FIT_CONFIGS["LL_LT"]["ww_edges"]   # [0.0, 0.3, 0.7, 1.0]

        ll_masks = {
            "all": np.ones_like(ew, dtype=bool),
            "lowD": ew < ll_cuts[1],
            "midD": (ew >= ll_cuts[1]) & (ew < ll_cuts[2]),
            "highD": ew >= ll_cuts[2],
        }
        lx_masks = {
            "all": np.ones_like(ew, dtype=bool),
            "lowD": ew < lx_cuts[1],
            "midD": (ew >= lx_cuts[1]) & (ew < lx_cuts[2]),
            "highD": ew >= lx_cuts[2],
        }
        for sname, m in ll_masks.items():
            out[f"pol1d_ll_{sname}_{proc}"] = _bin_1d(ll[m], w[m])
        for sname, m in lx_masks.items():
            out[f"pol1d_lx_{sname}_{proc}"] = _bin_1d(lx[m], w[m])

        # Unrolled 11-bin (LL) and 15-bin (LX) yields per process
        out[f"bins_ll_{proc}"] = unroll_2d_to_1d(
            ew, ll, w, FIT_CONFIGS["LL"]["ww_edges"], FIT_CONFIGS["LL"]["pol_edges"]
        )
        out[f"bins_lx_{proc}"] = unroll_2d_to_1d(
            ew, lx, w, FIT_CONFIGS["LL_LT"]["ww_edges"], FIT_CONFIGS["LL_LT"]["pol_edges"]
        )

    return out


def _evaluate_model_5fold(model_tag, folds, fold_scores_fn):
    print(f"\n>>> Extracting 5-fold diagnostics for: {model_tag}", flush=True)
    accum = {}
    per_fold_stats = []
    for fold in folds:
        t_f = time.time()
        sd = fold_scores_fn(fold)
        fh = _extract_fold_histograms(sd)
        for k, arr in fh.items():
            accum.setdefault(k, []).append(arr)

        # Quick summary stats for this fold
        ll_highD_bkg = sum(np.sum(fh[f"pol1d_ll_highD_{p}"]) for p in BKG_PROCS)
        ll_highD_bkg_top = sum(np.sum(fh[f"pol1d_ll_highD_{p}"][40:]) for p in BKG_PROCS)  # u_LL >= 0.8
        lx_highD_bkg = sum(np.sum(fh[f"pol1d_lx_highD_{p}"]) for p in BKG_PROCS)
        lx_highD_bkg_top = sum(np.sum(fh[f"pol1d_lx_highD_{p}"][35:]) for p in BKG_PROCS)  # u_LX >= 0.7
        per_fold_stats.append({
            "fold": fold,
            "ll_highD_non_ew_bkg_yield": float(ll_highD_bkg),
            "ll_bin11_non_ew_bkg_yield": float(ll_highD_bkg_top),
            "lx_highD_non_ew_bkg_yield": float(lx_highD_bkg),
            "lx_bin15_non_ew_bkg_yield": float(lx_highD_bkg_top),
        })
        print(
            f"  Fold {fold} done in {time.time() - t_f:.1f}s | "
            f"Non-EW bkg in D>=0.6 (LL): {ll_highD_bkg:.2f} (u>=0.8: {ll_highD_bkg_top:.2f}) | "
            f"D>=0.7 (LX): {lx_highD_bkg:.2f} (u>=0.7: {lx_highD_bkg_top:.2f})",
            flush=True,
        )

    mean_dict = {f"{model_tag}/{k}": np.mean(v, axis=0) for k, v in accum.items()}
    std_dict = {
        f"{model_tag}/{k}_std": np.std(v, axis=0, ddof=1) if len(v) > 1 else np.zeros_like(v[0])
        for k, v in accum.items()
        if k.startswith("bins_")
    }
    mean_dict.update(std_dict)
    return mean_dict, per_fold_stats


def _build_json_summary(npz_dict, folds, models_evaluated):
    summary = {
        "lumi_fb": 139.0,
        "folds": folds,
        "models": {},
    }
    for m in models_evaluated:
        def _g(key):
            return npz_dict[f"{m}/{key}"]

        ll_sig = _g("bins_ll_WWjj_EW_LL_WW_cmf")
        ll_oth = _g("bins_ll_WWjj_EW_LT_WW_cmf") + _g("bins_ll_WWjj_EW_TT_WW_cmf")
        ll_bkg = sum(_g(f"bins_ll_{p}") for p in BKG_PROCS)

        lx_sig = _g("bins_lx_WWjj_EW_LL_WW_cmf") + _g("bins_lx_WWjj_EW_LT_WW_cmf")
        lx_oth = _g("bins_lx_WWjj_EW_TT_WW_cmf")
        lx_bkg = sum(_g(f"bins_lx_{p}") for p in BKG_PROCS)

        # Quantiles / leakage metrics for Non-EW backgrounds
        ll_bkg_pol_all = sum(_g(f"pol1d_ll_all_{p}") for p in BKG_PROCS)
        lx_bkg_pol_all = sum(_g(f"pol1d_lx_all_{p}") for p in BKG_PROCS)
        ll_bkg_pol_highD = sum(_g(f"pol1d_ll_highD_{p}") for p in BKG_PROCS)
        lx_bkg_pol_highD = sum(_g(f"pol1d_lx_highD_{p}") for p in BKG_PROCS)

        edges = np.linspace(0.0, 1.0, N_BINS_1D + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

        def _moments(h):
            tot = float(np.sum(h))
            if tot <= 0:
                return {"yield": 0.0, "mean": 0.0, "std": 0.0, "frac_ge_0p7": 0.0, "frac_ge_0p8": 0.0}
            mu = float(np.sum(centers * h) / tot)
            sd = float(np.sqrt(np.sum(((centers - mu) ** 2) * h) / tot))
            return {
                "yield": round(tot, 4),
                "mean": round(mu, 4),
                "std": round(sd, 4),
                "frac_ge_0p7": round(float(np.sum(h[35:]) / tot), 4),
                "frac_ge_0p8": round(float(np.sum(h[40:]) / tot), 4),
            }

        summary["models"][m] = {
            "ll_bins_signal": [round(float(x), 4) for x in ll_sig],
            "ll_bins_other_ew": [round(float(x), 4) for x in ll_oth],
            "ll_bins_non_ew_bkg": [round(float(x), 4) for x in ll_bkg],
            "lx_bins_signal": [round(float(x), 4) for x in lx_sig],
            "lx_bins_other_ew": [round(float(x), 4) for x in lx_oth],
            "lx_bins_non_ew_bkg": [round(float(x), 4) for x in lx_bkg],
            "ll_highD_non_ew_bkg_yield": round(float(np.sum(ll_bkg[6:])), 4),
            "ll_highD_ew_purity": round(float(np.sum(ll_sig[6:] + ll_oth[6:]) / np.sum(ll_sig[6:] + ll_oth[6:] + ll_bkg[6:])), 4),
            "lx_highD_non_ew_bkg_yield": round(float(np.sum(lx_bkg[9:])), 4),
            "lx_highD_ew_purity": round(float(np.sum(lx_sig[9:] + lx_oth[9:]) / np.sum(lx_sig[9:] + lx_oth[9:] + lx_bkg[9:])), 4),
            "non_ew_bkg_pol_ll_allD": _moments(ll_bkg_pol_all),
            "non_ew_bkg_pol_ll_highD": _moments(ll_bkg_pol_highD),
            "non_ew_bkg_pol_lx_allD": _moments(lx_bkg_pol_all),
            "non_ew_bkg_pol_lx_highD": _moments(lx_bkg_pol_highD),
            "per_proc_pol_ll_allD": {p: _moments(_g(f"pol1d_ll_all_{p}")) for p in PROCS_ORDERED},
            "per_proc_pol_lx_allD": {p: _moments(_g(f"pol1d_lx_all_{p}")) for p in PROCS_ORDERED},
            "per_proc_pol_ll_highD": {p: _moments(_g(f"pol1d_ll_highD_{p}")) for p in PROCS_ORDERED},
            "per_proc_pol_lx_highD": {p: _moments(_g(f"pol1d_lx_highD_{p}")) for p in PROCS_ORDERED},
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dense_nn", "eventcnn", "singletask_part_128p", "unified_part_128p"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--lumi", type=float, default=139.0)
    parser.add_argument("--out-npz", default="stats/score_diagnostics_5fold.npz")
    parser.add_argument("--out-json", default="stats/score_diagnostics_5fold_summary.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Exporting 5-fold score diagnostics | device={device} | models={args.models} | folds={args.folds}", flush=True)

    all_npz = {}
    pre_scaler = PreScaler(SCALE_FN, feature_names=ParquetFoldDataset.FEATURE_COLUMNS)

    if "dense_nn" in args.models:
        files_dnn = get_all_parquet_files(str(repo_root / "Sample/Parquet/batch_sr_parquet_mg_sample"))

        def _ds_dnn(fps, proc, fold):
            task = "EW_vs_Background" if not proc.startswith("WWjj_EW_") else "PolState_LL_vs_LT_TT"
            return ParquetFoldDataset(fps, proc, i_fold=fold, fold_type="test", task=task, weight_strategy="hybrid", pre_scaler=pre_scaler)

        def _mod_dnn(fold, dev):
            ms = []
            for sd in ["ew_vs_bg", "pol_ll_vs_lt_tt", "pol_ll_lt_vs_tt"]:
                m = create_dnn_model(n_features=32, hidden_width=128, n_hidden_layers=4, dropout_rate=0.3, init_var_scale=2.952, device=dev)
                ckpt = repo_root / f"DNN/results/production_5fold/{sd}/hybrid/fold_{fold}/checkpoints/best_model.pt"
                m.load_state_dict(_load_ckpt_weights(ckpt, dev))
                m.eval()
                ms.append(m)
            return tuple(ms)

        d_out, _ = _evaluate_model_5fold(
            "dense_nn",
            args.folds,
            lambda f: _collect_three_binary_scores(files_dnn, _ds_dnn, _mod_dnn, f, device, 512, args.lumi),
        )
        all_npz.update(d_out)

    if "eventcnn" in args.models:
        files_cnn = get_all_parquet_files(str(repo_root / "Sample/Parquet/batch_lowlevel_constituent_mg_sample"))

        def _ds_cnn(fps, proc, fold):
            task = "EW_vs_Background" if not proc.startswith("WWjj_EW_") else "PolState_LL_vs_LT_TT"
            return CNNFoldDataset(
                fps, proc, i_fold=fold, fold_type="test", task=task, weight_strategy="hybrid",
                res=40, normalize_per_event=False, clean_duplicates=True, dataset_fraction=1.0, dataset_seed=42,
            )

        def _mod_cnn(fold, dev):
            ms = []
            for sd in ["ew_vs_bg", "pol_ll_vs_lt_tt", "pol_ll_lt_vs_tt"]:
                m = EventCNN(in_channels=3, n_filters=64, dense_hidden_dim=128, dropout_rate=0.1).to(dev)
                ckpt = repo_root / f"CNN/results/production_5fold/{sd}/hybrid/fold_{fold}/best_model.pt"
                m.load_state_dict(_load_ckpt_weights(ckpt, dev))
                m.eval()
                ms.append(m)
            return tuple(ms)

        d_out, _ = _evaluate_model_5fold(
            "eventcnn",
            args.folds,
            lambda f: _collect_three_binary_scores(files_cnn, _ds_cnn, _mod_cnn, f, device, 256, args.lumi),
        )
        all_npz.update(d_out)

    if "singletask_part_128p" in args.models:
        with open(repo_root / "ParT/configs/production_5fold/singletask_ew_vs_bg_eflow_light.yaml") as f:
            st_cfg = SimpleNamespace(**yaml.safe_load(f))
        files_st = get_all_parquet_files(str(repo_root / st_cfg.parquet_dir))

        def _ds_st(fps, proc, fold):
            return ParTFoldDataset(
                fps, proc, i_fold=fold, fold_type="test", task="MultiHead_EW_and_Pol_3Class",
                weight_strategy="hybrid", pt_log_scale=st_cfg.pt_log_scale, max_particles=st_cfg.max_particles,
                num_channels=st_cfg.num_channels,
            )

        def _mod_st(fold, dev):
            ms = []
            for sd in [
                "singletask_ew_vs_bg_eflow_light",
                "singletask_pol_ll_vs_lt_tt_eflow_light",
                "singletask_pol_ll_lt_vs_tt_eflow_light",
            ]:
                m = create_model_from_config(st_cfg, num_channels=st_cfg.num_channels).to(dev)
                ckpt = repo_root / f"ParT/results/production_5fold/{sd}/hybrid/fold_{fold}/checkpoints/best_model.pt"
                m.load_state_dict(_load_ckpt_weights(ckpt, dev))
                m.eval()
                ms.append(m)
            return tuple(ms)

        d_out, _ = _evaluate_model_5fold(
            "singletask_part_128p",
            args.folds,
            lambda f: _collect_three_binary_scores(files_st, _ds_st, _mod_st, f, device, 256, args.lumi),
        )
        all_npz.update(d_out)

    if "unified_part_128p" in args.models:
        with open(repo_root / "ParT/configs/production_5fold/unified_part_3class_128p.yaml") as f:
            un_cfg = SimpleNamespace(**yaml.safe_load(f))
        files_un = get_all_parquet_files(str(repo_root / un_cfg.parquet_dir))

        d_out, _ = _evaluate_model_5fold(
            "unified_part_128p",
            args.folds,
            lambda f: _collect_unified_part_scores(
                files_un, un_cfg, "ParT/results/production_5fold/unified_part_3class_128p/hybrid", f, device, args.lumi
            ),
        )
        all_npz.update(d_out)

    out_npz = repo_root / args.out_npz
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **all_npz)

    summary = _build_json_summary(all_npz, args.folds, args.models)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    out_json = repo_root / args.out_json
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved diagnostics to {out_npz} and {out_json} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
