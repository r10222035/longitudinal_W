"""Main entry point for WW polarization Particle Transformer (ParT) training.

Orchestrates 5-fold cross-validation with PyTorch ParT training, validation, and testing.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any
import datetime
import time
import yaml

import numpy as np
import torch

# Add workspace and DNN directory to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "DNN"))

from ParT.data_loader import create_fold_loaders
from ParT.model import create_model_from_config
from ParT.train import (
    Trainer,
    MultiHeadTrainer,
    plot_auc_history,
    plot_loss_history,
    plot_multihead_history,
    save_metrics_json,
    plot_score_distribution,
)

from DNN.config import TASK_DEFINITIONS


class ParTTrainingConfig:
    """Hyperparameter configuration for Particle Transformer training."""

    def __init__(self, **kwargs: Any):
        for key, value in kwargs.items():
            setattr(self, key, value)
            
    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def load_part_config(config_path: str, overrides: Dict[str, Any] = None) -> ParTTrainingConfig:
    """Load config from YAML with runtime overrides."""
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f) or {}
        
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                config_data[key] = value
                
    return ParTTrainingConfig(**config_data)


def get_dataset_sizes(dataset, config: ParTTrainingConfig) -> Dict[str, int]:
    """Count signal and background samples in the dataset using cached labels."""
    task_def = TASK_DEFINITIONS.get(config.task)
    sig_label = task_def["signal_label"] if task_def and "signal_label" in task_def else 1
    bg_label = task_def["background_label"] if task_def and "background_label" in task_def else 0
    
    if hasattr(dataset, "datasets"):
        datasets = dataset.datasets
    else:
        datasets = [dataset]
        
    sig_count = 0
    bg_count = 0
    for ds in datasets:
        if hasattr(ds, "labels"):
            labels = ds.labels
            if labels.ndim == 2:
                sig_count += int(np.sum(labels[:, 0] == 1))
                bg_count += int(np.sum(labels[:, 0] == 0))
            else:
                sig_count += int(np.sum(labels == sig_label))
                bg_count += int(np.sum(labels == bg_label))
            
    return {
        "signal": sig_count,
        "background": bg_count,
        "total": sig_count + bg_count,
    }


def train_single_fold(
    i_fold: int,
    config: ParTTrainingConfig,
    device: torch.device,
) -> Dict:
    """Train and evaluate ParT model for a single fold."""
    t_fold_start = time.time()
    
    print(f"\n{'='*70}")
    print(f"FOLD {i_fold} / 5")
    print(f"{'='*70}\n")
    
    # Create output directory for this fold
    fold_output_dir = Path(config.output_dir) / f"fold_{i_fold}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = fold_output_dir / "checkpoints"
    
    # Create data loaders
    print(f"Loading data for fold {i_fold}...")
    train_loader, val_loader, test_loader = create_fold_loaders(
        parquet_dir=config.parquet_dir,
        i_fold=i_fold,
        task=config.task,
        weight_strategy=config.weight_strategy,
        pt_log_scale=config.pt_log_scale,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        balance_weights=config.balance_signal_background_weights,
        max_particles=getattr(config, "max_particles", 128),
        num_channels=config.num_channels,
        clean_duplicates=getattr(config, "clean_duplicates", True),
        use_met=getattr(config, "use_met", False),
        use_mass=getattr(config, "use_mass", False),
        use_standard_scaler=getattr(config, "use_standard_scaler", False),
        dataset_fraction=getattr(config, "dataset_fraction", 1.0),
        dataset_seed=getattr(config, "dataset_seed", 42),
    )
    
    # Determine model input channels dynamically from the dataset
    if hasattr(train_loader.dataset, "datasets") and len(train_loader.dataset.datasets) > 0:
        model_num_channels = train_loader.dataset.datasets[0].num_channels
    elif hasattr(train_loader.dataset, "num_channels"):
        model_num_channels = train_loader.dataset.num_channels
    else:
        model_num_channels = config.num_channels

    print(
        f"Train: {len(train_loader.dataset)} samples | "
        f"Val: {len(val_loader.dataset)} samples | "
        f"Test: {len(test_loader.dataset)} samples\n"
    )
    
    # Create model
    interaction_type = getattr(config, "interaction_type", "default")
    print("Creating ParT model...")
    model = create_model_from_config(config, num_channels=model_num_channels)
        
    print(f"Model architecture:")
    print(f"  - Model Type: {getattr(config, 'model_structure', 'Custom')}")
    print(f"  - Interaction Type: {interaction_type}")
    print(f"  - Input channels (types): {model_num_channels}")
    print(f"  - pt_log_scale: {config.pt_log_scale}")
    print(f"  - ParAtte Blocks: {model.model_params.get('num_ParAtteBlock')}")
    print(f"  - ClassAtte Blocks: {model.model_params.get('num_ClassAtteBlock')}")
    print(f"  - Attention Heads: {model.model_params['ParAtteBlock'].get('num_heads')}")
    print(f"  - FFN Dimension: {model.model_params['ParAtteBlock'].get('fc_dim')}")
    print(f"  - Embed Dims: {model.model_params['ParEmbed'].get('embed_dim')}\n")
    
    is_multi_head = getattr(config, "is_multi_head", False) or getattr(config, "task", "").startswith("MultiHead")

    # Train model
    weight_decay = getattr(config, "weight_decay", 0.01)
    warmup_epochs = getattr(config, "warmup_epochs", 5)
    optimizer_type = getattr(config, "optimizer", "AdamW")

    if is_multi_head:
        trainer = MultiHeadTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            learning_rate=config.learning_rate,
            weight_decay=weight_decay,
            warmup_epochs=warmup_epochs,
            optimizer_type=optimizer_type,
            loss_weight_pol=getattr(config, "loss_weight_pol", 1.0),
            max_epochs=config.max_epochs,
            early_stopping_patience=getattr(config, "early_stopping_patience", 20),
            checkpoint_dir=str(checkpoint_dir),
        )
    else:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            learning_rate=config.learning_rate,
            weight_decay=weight_decay,
            warmup_epochs=warmup_epochs,
            optimizer_type=optimizer_type,
            max_epochs=config.max_epochs,
            early_stopping_patience=getattr(config, "early_stopping_patience", 20),
            checkpoint_dir=str(checkpoint_dir),
        )
    
    print("Starting training...\n")
    history = trainer.train()
    
    # Save results
    history_path = fold_output_dir / "training_history.json"
    save_metrics_json(history, str(history_path))
    
    # Plot training history and score distribution
    if is_multi_head:
        plot_multihead_history(history, str(fold_output_dir))
        print("Generating multi-head score distribution plots on test set...")
        preds = trainer.get_predictions(test_loader)
        plot_score_distribution(
            probs=preds["probs_ew"],
            labels=preds["labels_ew"],
            task_name="EW_vs_Background",
            output_path=str(fold_output_dir / "score_distribution_ew.pdf"),
        )
        pol_mask = preds["labels_pol"] >= 0
        if pol_mask.any():
            if "probs_ll" in preds and np.any(preds["probs_ll"]):
                bin_ll = (preds["labels_pol"][pol_mask] == 0).astype(int)
                plot_score_distribution(
                    probs=preds["probs_ll"][pol_mask],
                    labels=bin_ll,
                    task_name="PolState_LL_vs_LT_TT",
                    output_path=str(fold_output_dir / "score_distribution_pol_ll.pdf"),
                )
                bin_lx = (preds["labels_pol"][pol_mask] <= 1).astype(int)
                plot_score_distribution(
                    probs=preds["probs_lx"][pol_mask],
                    labels=bin_lx,
                    task_name="PolState_LL_LT_vs_TT",
                    output_path=str(fold_output_dir / "score_distribution_pol_lx.pdf"),
                )
            else:
                plot_score_distribution(
                    probs=preds["probs_pol"][pol_mask],
                    labels=preds["labels_pol"][pol_mask],
                    task_name="PolState_LL_vs_LT_TT",
                    output_path=str(fold_output_dir / "score_distribution_pol.pdf"),
                )
        fold_results = {
            "fold": i_fold,
            "best_val_loss": getattr(trainer, "best_val_loss", None),
            "best_val_roc_auc": trainer.best_val_auc,
            "test_ew_auc": history["test_ew_auc"],
            "test_pol_auc": history["test_pol_auc"],
            "test_pol_ll_auc": history.get("test_pol_ll_auc"),
            "test_pol_lx_auc": history.get("test_pol_lx_auc"),
            "test_mean_auc": history["test_mean_auc"],
            "test_roc_auc": history["test_mean_auc"],
            "output_dir": str(fold_output_dir),
            "duration_seconds": time.time() - t_fold_start,
            "data_size": {
                "train": get_dataset_sizes(train_loader.dataset, config),
                "val": get_dataset_sizes(val_loader.dataset, config),
                "test": get_dataset_sizes(test_loader.dataset, config),
            }
        }
    else:
        loss_plot_path = fold_output_dir / "loss_history.pdf"
        auc_plot_path = fold_output_dir / "auc_history.pdf"
        plot_loss_history(history, str(loss_plot_path))
        plot_auc_history(history, str(auc_plot_path))
        
        print("Generating score distribution plot on test set...")
        probs, labels, _ = trainer.get_predictions(test_loader)
        score_plot_path = fold_output_dir / "score_distribution.pdf"
        plot_score_distribution(
            probs=probs,
            labels=labels,
            task_name=config.task,
            output_path=str(score_plot_path),
        )
        fold_results = {
            "fold": i_fold,
            "best_val_roc_auc": trainer.best_val_auc,
            "test_roc_auc": history["test_roc_auc"],
            "output_dir": str(fold_output_dir),
            "duration_seconds": time.time() - t_fold_start,
            "data_size": {
                "train": get_dataset_sizes(train_loader.dataset, config),
                "val": get_dataset_sizes(val_loader.dataset, config),
                "test": get_dataset_sizes(test_loader.dataset, config),
            }
        }
    
    return fold_results


def run_cross_validation(config: ParTTrainingConfig, device: torch.device) -> None:
    """Run full 5-fold cross-validation."""
    start_time = datetime.datetime.now()
    t0 = time.time()

    print(f"\n{'='*70}")
    print("WW POLARIZATION STATE ParT - 5-FOLD CROSS-VALIDATION")
    print(f"{'='*70}")
    print(f"Task: {TASK_DEFINITIONS[config.task]['name']}")
    print(f"Weight strategy: {config.weight_strategy}")
    print(f"Device: {device}")
    print(f"Parquet dir: {config.parquet_dir}")
    print(f"Output dir: {config.output_dir}\n")
    
    # Set random seed for reproducibility
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    
    # Create output directory
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Train each fold
    all_results = []
    
    folds_to_run = [config.fold] if getattr(config, "fold", None) is not None else list(range(5))
    for i_fold in folds_to_run:
        fold_results = train_single_fold(i_fold, config, device)
        all_results.append(fold_results)
    
    # Print cross-validation summary
    print(f"\n{'='*70}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*70}\n")
    
    val_aucs = [r["best_val_roc_auc"] for r in all_results]
    test_aucs = [r["test_roc_auc"] for r in all_results]
    
    print("Per-fold results:")
    for result in all_results:
        print(
            f"  Fold {result['fold']}: "
            f"Val ROC-AUC = {result['best_val_roc_auc']:.6f}, "
            f"Test ROC-AUC = {result['test_roc_auc']:.6f}"
        )
    
    print(f"\nValidation ROC-AUC: {np.mean(val_aucs):.6f} ± {np.std(val_aucs):.6f}")
    is_multi_head = getattr(config, "is_multi_head", False) or getattr(config, "task", "") == "MultiHead_EW_and_LL_vs_LT_TT"
    if is_multi_head:
        test_ew_aucs = [r["test_ew_auc"] for r in all_results if "test_ew_auc" in r]
        test_pol_aucs = [r["test_pol_auc"] for r in all_results if "test_pol_auc" in r]
        print(f"Test EW ROC-AUC:   {np.mean(test_ew_aucs):.6f} ± {np.std(test_ew_aucs):.6f}")
        print(f"Test Pol ROC-AUC:  {np.mean(test_pol_aucs):.6f} ± {np.std(test_pol_aucs):.6f}")
        print(f"Test Mean ROC-AUC: {np.mean(test_aucs):.6f} ± {np.std(test_aucs):.6f}\n")
    else:
        print(f"Test ROC-AUC:       {np.mean(test_aucs):.6f} ± {np.std(test_aucs):.6f}\n")
    
    # Compute timing information
    end_time = datetime.datetime.now()
    duration_seconds = time.time() - t0
    m, s = divmod(int(duration_seconds), 60)
    h, m = divmod(m, 60)
    duration_formatted = f"{h}:{m:02d}:{s:02d}"
    
    time_info = {
        "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_seconds": float(duration_seconds),
        "duration_formatted": duration_formatted,
    }
    
    # Aggregate data sizes
    fold0_ds = all_results[0]["data_size"]
    total_signal = fold0_ds["train"]["signal"] + fold0_ds["val"]["signal"] + fold0_ds["test"]["signal"]
    total_background = fold0_ds["train"]["background"] + fold0_ds["val"]["background"] + fold0_ds["test"]["background"]
    total_samples = total_signal + total_background
    
    train_signals = [r["data_size"]["train"]["signal"] for r in all_results]
    train_backgrounds = [r["data_size"]["train"]["background"] for r in all_results]
    train_totals = [r["data_size"]["train"]["total"] for r in all_results]
    
    val_signals = [r["data_size"]["val"]["signal"] for r in all_results]
    val_backgrounds = [r["data_size"]["val"]["background"] for r in all_results]
    val_totals = [r["data_size"]["val"]["total"] for r in all_results]
    
    test_signals = [r["data_size"]["test"]["signal"] for r in all_results]
    test_backgrounds = [r["data_size"]["test"]["background"] for r in all_results]
    test_totals = [r["data_size"]["test"]["total"] for r in all_results]
    
    data_size_summary = {
        "total_dataset": {
            "signal": total_signal,
            "background": total_background,
            "total": total_samples
        },
        "train_mean": {
            "signal": float(np.mean(train_signals)),
            "background": float(np.mean(train_backgrounds)),
            "total": float(np.mean(train_totals))
        },
        "val_mean": {
            "signal": float(np.mean(val_signals)),
            "background": float(np.mean(val_backgrounds)),
            "total": float(np.mean(val_totals))
        },
        "test_mean": {
            "signal": float(np.mean(test_signals)),
            "background": float(np.mean(test_backgrounds)),
            "total": float(np.mean(test_totals))
        }
    }
    
    # Save summary
    summary = {
        "task": config.task,
        "n_folds": len(folds_to_run),
        "time_info": time_info,
        "data_size": data_size_summary,
        "config": config.to_dict(),
        "results": all_results,
        "summary": {
            "val_roc_auc_mean": float(np.mean(val_aucs)),
            "val_roc_auc_std": float(np.std(val_aucs)),
            "test_roc_auc_mean": float(np.mean(test_aucs)),
            "test_roc_auc_std": float(np.std(test_aucs)),
        },
    }
    
    summary_path = Path(config.output_dir) / "cv_summary.json"
    import json as json_lib
    with open(summary_path, "w", encoding="utf-8") as f:
        json_lib.dump(summary, f, indent=2)
    
    print(f"Summary saved to {summary_path}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train WW polarization ParT with 5-fold cross-validation"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="ParT/configs/default_config.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--parquet_dir",
        type=str,
        default=None,
        help="Override the Parquet batch directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override the output directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU if available",
    )
    parser.add_argument(
        "--weight_strategy",
        type=str,
        default="hybrid",
        choices=["hybrid"],
        help="Sample-weight strategy to use",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override maximum number of training epochs",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Train only a single fold (e.g. 0)"
    )
    parser.add_argument(
        "--interaction_type",
        type=str,
        default=None,
        choices=["default", "eta_phi_dr"],
        help="Override the interaction feature type",
    )
    parser.add_argument(
        "--use_mass",
        action="store_true",
        help="Enable mass feature in kinematics"
    )
    parser.add_argument(
        "--use_standard_scaler",
        action="store_true",
        help="Enable StandardScaler for continuous features (fit on train fold)"
    )
    parser.add_argument(
        "--dataset_fraction",
        type=float,
        default=None,
        help="Fraction of dataset to subsample (0.0 < fraction <= 1.0)"
    )
    parser.add_argument(
        "--dataset_seed",
        type=int,
        default=None,
        help="Random seed for dataset subsampling"
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=None,
        help="Override early stopping patience",
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Timestamp string or 'auto' to prepend YYYYMMDD_HHMMSS to top-level output directory under results"
    )

    args = parser.parse_args()

    config = load_part_config(
        config_path=args.config,
        overrides={
            "parquet_dir": args.parquet_dir,
            "output_dir": args.output_dir,
            "seed": args.seed,
            "weight_strategy": args.weight_strategy,
            "max_epochs": args.epochs,
            "fold": args.fold,
            "interaction_type": args.interaction_type,
            "early_stopping_patience": args.early_stopping_patience,
            "use_mass": args.use_mass if args.use_mass else None,
            "use_standard_scaler": args.use_standard_scaler if args.use_standard_scaler else None,
            "dataset_fraction": args.dataset_fraction,
            "dataset_seed": args.dataset_seed,
        },
    )

    # Format output directory with top-level timestamp if requested
    raw_output_dir = Path(config.output_dir)
    timestamp_str = args.timestamp
    if timestamp_str == "auto":
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if timestamp_str:
        parts = list(raw_output_dir.parts)
        if "results" in parts:
            idx = parts.index("results")
            if idx + 1 < len(parts):
                top_folder = parts[idx + 1]
                # Avoid duplicating timestamp if already present
                if not (len(top_folder) >= 15 and top_folder[:8].isdigit() and top_folder[8] == "_"):
                    parts[idx + 1] = f"{timestamp_str}_{top_folder}"
        else:
            if not (len(parts[0]) >= 15 and parts[0][:8].isdigit() and parts[0][8] == "_"):
                parts[0] = f"{timestamp_str}_{parts[0]}"
        raw_output_dir = Path(*parts)

    # Align with the directory naming structure of DNN
    config.output_dir = str(raw_output_dir / config.weight_strategy)

    # Determine device
    if args.gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Run training
    run_cross_validation(config, device)


if __name__ == "__main__":
    main()
