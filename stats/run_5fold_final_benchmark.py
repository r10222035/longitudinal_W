#!/usr/bin/env python3
"""
Final 5-Fold Benchmark Evaluation:
Evaluates all four production_5fold architectures across Folds 0-4 under the
signal-region effective cross sections (PROCESS_WEIGHTS in DNN/config.py) and
11/15-bin pyhf profile likelihood:
  1. Dense-NN (5-fold, 32 features)
  2. EventCNN (5-fold, 3x40x40 image)
  3. Single-task ParT 128p (5-fold, Folds 0-4)
  4. Multi-task ParT 128p (5-fold, u_LL/u_LX primary + raw P_LL/P_LX reference)
Outputs unified 5-fold ROC-AUC (Mean +/- Std) and pyhf Z_0 / 95% CL upper limits to
stats/results_5fold_final.json.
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
from stats.run_phase0_benchmark import (
    TARGET_PROCS,
    run_mode_fit,
    compute_multiclass_aucs,
    summarize_records,
    eval_unified_part,
)


def _summarize_aucs(auc_records):
    n = len(auc_records)
    return {
        k: {
            "mean": float(np.mean([a[k] for a in auc_records])),
            "std": float(np.std([a[k] for a in auc_records], ddof=1)) if n > 1 else 0.0,
            "std_pop": float(np.std([a[k] for a in auc_records], ddof=0)),
            "values": [float(a[k]) for a in auc_records],
        }
        for k in ["ew_auc", "ll_auc", "lx_auc"]
    }


def _load_ckpt_weights(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt


def _eval_three_binary_models(name, folds, device, lumi, parquet_dir, dataset_fn, model_loader_fn, batch_size):
    print(f"\n================ {name} (Folds {folds}) ================", flush=True)
    files_by_process = get_all_parquet_files(str(repo_root / parquet_dir))
    records = []
    auc_records = []

    for fold in folds:
        m_ew, m_ll, m_lx = model_loader_fn(fold, device)
        scores_dict = {}

        for proc, file_paths in sorted(files_by_process.items()):
            if proc not in TARGET_PROCS:
                continue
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
                "scores_ew": np.concatenate(ew_l),
                "scores_ll": np.concatenate(ll_l),
                "scores_lx": np.concatenate(lx_l),
                "weights": np.full(n_test, (PROCESS_WEIGHTS[proc] * lumi) / n_test, dtype=np.float64),
            }

        res_ll = run_mode_fit(scores_dict, "LL", pol_key="scores_ll", lumi=lumi)
        res_lx = run_mode_fit(scores_dict, "LL_LT", pol_key="scores_lx", lumi=lumi)
        aucs = compute_multiclass_aucs(scores_dict, "scores_ll", "scores_lx")
        records.append({"fold": fold, "LL": res_ll, "LX": res_lx})
        auc_records.append(aucs)
        print(
            f"  Fold {fold} | AUC=({aucs['ew_auc']:.4f}, {aucs['ll_auc']:.4f}, {aucs['lx_auc']:.4f}) | "
            f"LL: Z0={res_ll['Z_0']:.4f} lim={res_ll['median_limit']:.4f} | "
            f"LX: Z0={res_lx['Z_0']:.4f} lim={res_lx['median_limit']:.4f}",
            flush=True,
        )

    summary = summarize_records(name, records)
    summary["aucs"] = _summarize_aucs(auc_records)
    return summary


def eval_dense_nn_5fold(folds, device, lumi=139.0):
    pre_scaler = PreScaler(SCALE_FN, feature_names=ParquetFoldDataset.FEATURE_COLUMNS)

    def _dataset(file_paths, proc, fold):
        task = "EW_vs_Background" if not proc.startswith("WWjj_EW_") else "PolState_LL_vs_LT_TT"
        return ParquetFoldDataset(
            file_paths,
            proc,
            i_fold=fold,
            fold_type="test",
            task=task,
            weight_strategy="hybrid",
            pre_scaler=pre_scaler,
        )

    def _models(fold, dev):
        models = []
        for subdir in ["ew_vs_bg", "pol_ll_vs_lt_tt", "pol_ll_lt_vs_tt"]:
            m = create_dnn_model(
                n_features=32,
                hidden_width=128,
                n_hidden_layers=4,
                dropout_rate=0.3,
                init_var_scale=2.952,
                device=dev,
            )
            ckpt = repo_root / f"DNN/results/production_5fold/{subdir}/hybrid/fold_{fold}/checkpoints/best_model.pt"
            m.load_state_dict(_load_ckpt_weights(ckpt, dev))
            m.eval()
            models.append(m)
        return tuple(models)

    return _eval_three_binary_models(
        "[1] DENSE-NN", folds, device, lumi, "Sample/Parquet/batch_sr_parquet_mg_sample", _dataset, _models, 512
    )


def eval_eventcnn_5fold(folds, device, lumi=139.0):
    def _dataset(file_paths, proc, fold):
        task = "EW_vs_Background" if not proc.startswith("WWjj_EW_") else "PolState_LL_vs_LT_TT"
        return CNNFoldDataset(
            file_paths,
            proc,
            i_fold=fold,
            fold_type="test",
            task=task,
            weight_strategy="hybrid",
            res=40,
            normalize_per_event=False,
            clean_duplicates=True,
            dataset_fraction=1.0,
            dataset_seed=42,
        )

    def _models(fold, dev):
        models = []
        for subdir in ["ew_vs_bg", "pol_ll_vs_lt_tt", "pol_ll_lt_vs_tt"]:
            m = EventCNN(in_channels=3, n_filters=64, dense_hidden_dim=128, dropout_rate=0.1).to(dev)
            ckpt = repo_root / f"CNN/results/production_5fold/{subdir}/hybrid/fold_{fold}/best_model.pt"
            m.load_state_dict(_load_ckpt_weights(ckpt, dev))
            m.eval()
            models.append(m)
        return tuple(models)

    return _eval_three_binary_models(
        "[2] EVENTCNN", folds, device, lumi, "Sample/Parquet/batch_lowlevel_constituent_mg_sample", _dataset, _models, 256
    )


def eval_singletask_part_5fold(folds, device, lumi=139.0):
    with open(repo_root / "ParT/configs/production_5fold/singletask_ew_vs_bg_eflow_light.yaml") as f:
        cfg_obj = SimpleNamespace(**yaml.safe_load(f))

    def _dataset(file_paths, proc, fold):
        return ParTFoldDataset(
            file_paths,
            proc,
            i_fold=fold,
            fold_type="test",
            task="MultiHead_EW_and_Pol_3Class",
            weight_strategy="hybrid",
            pt_log_scale=cfg_obj.pt_log_scale,
            max_particles=cfg_obj.max_particles,
            num_channels=cfg_obj.num_channels,
        )

    def _models(fold, dev):
        models = []
        for subdir in [
            "singletask_ew_vs_bg_eflow_light",
            "singletask_pol_ll_vs_lt_tt_eflow_light",
            "singletask_pol_ll_lt_vs_tt_eflow_light",
        ]:
            m = create_model_from_config(cfg_obj, num_channels=cfg_obj.num_channels).to(dev)
            ckpt = repo_root / f"ParT/results/production_5fold/{subdir}/hybrid/fold_{fold}/checkpoints/best_model.pt"
            m.load_state_dict(_load_ckpt_weights(ckpt, dev))
            m.eval()
            models.append(m)
        return tuple(models)

    return _eval_three_binary_models(
        "[3] SINGLE-TASK ParT 128p", folds, device, lumi, cfg_obj.parquet_dir, _dataset, _models, 256
    )


def main():
    parser = argparse.ArgumentParser(description="Final 5-Fold Benchmark")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--lumi", type=float, default=139.0)
    parser.add_argument("--output-json", default="stats/results_5fold_final.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Final 5-Fold Benchmark | device={device} | folds={args.folds} | lumi={args.lumi}", flush=True)
    print(f"PROCESS_WEIGHTS = { {k: v for k, v in PROCESS_WEIGHTS.items() if k in TARGET_PROCS} }", flush=True)

    out_path = repo_root / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_out = {
        "device": str(device),
        "lumi_fb": args.lumi,
        "folds": args.folds,
        "process_weights_fb": {k: PROCESS_WEIGHTS[k] for k in sorted(TARGET_PROCS)},
        "expected_yields_139fb": {k: round(PROCESS_WEIGHTS[k] * args.lumi, 4) for k in sorted(TARGET_PROCS)},
        "results": {},
    }

    def _save():
        all_out["elapsed_sec"] = round(time.time() - t0, 2)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)

    all_out["results"]["dense_nn"] = eval_dense_nn_5fold(args.folds, device, args.lumi)
    _save()
    all_out["results"]["eventcnn"] = eval_eventcnn_5fold(args.folds, device, args.lumi)
    _save()
    all_out["results"]["singletask_part_128p"] = eval_singletask_part_5fold(args.folds, device, args.lumi)
    _save()
    all_out["results"]["unified_part_128p"] = eval_unified_part(
        "ParT/configs/production_5fold/unified_part_3class_128p.yaml",
        "ParT/results/production_5fold/unified_part_3class_128p/hybrid",
        args.folds,
        "[4] MULTI-TASK ParT 128p",
        device,
        args.lumi,
    )
    _save()

    print(f"\nAll 4 architectures finished in {all_out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
