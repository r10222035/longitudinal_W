"""Training loop and utilities for WW polarization Particle Transformer (ParT).

Includes Trainer class, metrics calculation, and logging/checkpointing.
"""

import os
import sys
from pathlib import Path
from typing import Tuple, Dict, Optional, List, Any
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# Add workspace directory to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from DNN.train import (
    compute_weighted_loss,
    compute_roc_auc,
    compute_metrics,
    plot_loss_history,
    plot_auc_history,
    save_metrics_json,
)
from DNN.config import balance_signal_background_weights


class Trainer:
    """Training orchestrator for Particle Transformer (ParT) model."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device = torch.device("cpu"),
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
        warmup_epochs: int = 5,
        optimizer_type: str = "AdamW",
        max_epochs: int = 200,
        early_stopping_patience: int = 20,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        
        # Optimizer (Support AdamW or Adam)
        if optimizer_type.lower() == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
        
        # Warmup and LR Scheduler
        self.warmup_start_lr = 1e-6
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=max(max_epochs - self.warmup_epochs, 1), 
            eta_min=1e-6
        )
        
        # Checkpoint directory
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = checkpoint_dir
        self.best_checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")
        
        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_roc_auc": [],
            "val_roc_auc": [],
            "test_roc_auc": None,
        }
        
        self.best_val_loss = float("inf")
        self.best_val_auc = -1.0
        self.epochs_without_improvement = 0

    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch.

        Returns:
            (loss, roc_auc)
        """
        self.model.train()
        
        all_logits = []
        all_labels = []
        all_weights = []
        total_weighted_loss = 0.0
        total_weight_sum = 0.0
        
        bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        for batch_features, batch_labels, batch_weights, batch_event_ids in self.train_loader:
            # Move to device
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = batch_weights.to(self.device)
            
            # Forward pass
            logits = self.model(batch_features)
            
            # Compute loss
            loss = compute_weighted_loss(logits, batch_labels, batch_weights)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping to stabilize Transformer training
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Accumulate global weighted loss and weight sum for tracking
            logits_sq = logits.squeeze(-1)
            labels_f = batch_labels.float()
            weights_f = batch_weights.float()
            unreduced_loss = bce_loss(logits_sq, labels_f)
            total_weighted_loss += (unreduced_loss * weights_f).sum().item()
            total_weight_sum += weights_f.sum().item()
            
            # Store for AUC computation
            all_logits.append(logits.detach().cpu().numpy().squeeze())
            all_labels.append(batch_labels.cpu().numpy())
            all_weights.append(batch_weights.cpu().numpy())
        
        # Average loss
        avg_loss = total_weighted_loss / max(total_weight_sum, 1e-12)
        
        # Compute ROC-AUC
        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        all_weights = np.concatenate(all_weights)
        
        roc_auc = compute_roc_auc(all_logits, all_labels, all_weights)
        
        return avg_loss, roc_auc

    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """Validate model on validation set.

        Returns:
            (loss, roc_auc)
        """
        self.model.eval()
        
        all_logits = []
        all_labels = []
        all_weights = []
        total_weighted_loss = 0.0
        total_weight_sum = 0.0
        
        bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        for batch_features, batch_labels, batch_weights, batch_event_ids in self.val_loader:
            # Move to device
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = batch_weights.to(self.device)
            
            # Forward pass
            logits = self.model(batch_features)
            
            # Accumulate global weighted loss and weight sum for tracking
            logits_sq = logits.squeeze(-1)
            labels_f = batch_labels.float()
            weights_f = batch_weights.float()
            unreduced_loss = bce_loss(logits_sq, labels_f)
            total_weighted_loss += (unreduced_loss * weights_f).sum().item()
            total_weight_sum += weights_f.sum().item()
            
            # Store for AUC computation
            all_logits.append(logits.cpu().numpy().squeeze())
            all_labels.append(batch_labels.cpu().numpy())
            all_weights.append(batch_weights.cpu().numpy())
        
        # Average loss
        avg_loss = total_weighted_loss / max(total_weight_sum, 1e-12)
        
        # Compute ROC-AUC
        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        all_weights = np.concatenate(all_weights)
        
        roc_auc = compute_roc_auc(all_logits, all_labels, all_weights)
        
        return avg_loss, roc_auc

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluate model on a given data split."""
        self.model.eval()
        
        all_logits = []
        all_labels = []
        all_weights = []
        
        for batch_features, batch_labels, batch_weights, batch_event_ids in loader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = batch_weights.to(self.device)
            
            logits = self.model(batch_features)
            
            all_logits.append(logits.cpu().numpy().squeeze())
            all_labels.append(batch_labels.cpu().numpy())
            all_weights.append(batch_weights.cpu().numpy())
        
        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        all_weights = np.concatenate(all_weights)
        
        metrics = compute_metrics(all_logits, all_labels, all_weights)
        
        return metrics

    @torch.no_grad()
    def get_predictions(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get model predictions (probabilities), true labels, and weights.
        
        Returns:
            Tuple of (probabilities, labels, weights)
        """
        self.model.eval()
        
        all_logits = []
        all_labels = []
        all_weights = []
        
        for batch_features, batch_labels, batch_weights, batch_event_ids in loader:
            batch_features = batch_features.to(self.device)
            logits = self.model(batch_features)
            
            all_logits.append(logits.cpu().numpy().squeeze())
            all_labels.append(batch_labels.numpy())
            all_weights.append(batch_weights.numpy())
            
        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        all_weights = np.concatenate(all_weights)
        
        probs = 1.0 / (1.0 + np.exp(-all_logits))
        
        return probs, all_labels, all_weights

    def save_checkpoint(self, checkpoint_path: str, epoch: Optional[int] = None) -> None:
        """Save model checkpoint."""
        torch.save(self.model.state_dict(), checkpoint_path)
        if epoch is not None:
            print(f"Saved checkpoint to {checkpoint_path} (Epoch {epoch + 1})")
        else:
            print(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint."""
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=True))
        print(f"Loaded checkpoint from {checkpoint_path}")

    def train(self) -> Dict:
        """Full training loop with early stopping.

        Returns:
            Training history dictionary
        """
        print(f"Starting training for {self.max_epochs} epochs...")
        print(f"Early stopping patience: {self.early_stopping_patience} epochs (Criterion: Validation ROC-AUC)\n")
        
        t_start = time.time()
        
        for epoch in range(self.max_epochs):
            # Apply linear warmup if in warmup epochs
            if epoch < self.warmup_epochs:
                lr = self.warmup_start_lr + (self.learning_rate - self.warmup_start_lr) * (epoch / self.warmup_epochs)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr
                    
            # Train
            train_loss, train_auc = self.train_epoch()
            
            # Validate
            val_loss, val_auc = self.validate()
            
            # Step scheduler if warmup is finished
            if epoch >= self.warmup_epochs:
                self.scheduler.step()
                
            # Store history
            self.history["train_loss"].append(train_loss)
            self.history["train_roc_auc"].append(train_auc)
            self.history["val_loss"].append(val_loss)
            self.history["val_roc_auc"].append(val_auc)
            
            # Print progress every 10 epochs, at the first epoch, or every epoch if max_epochs <= 10
            if epoch == 0 or (epoch + 1) % 10 == 0 or self.max_epochs <= 10:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"Epoch {epoch+1:3d} | "
                    f"LR: {current_lr:.2e} | "
                    f"Train Loss: {train_loss:.6f} AUC: {train_auc:.6f} | "
                    f"Val Loss: {val_loss:.6f} AUC: {val_auc:.6f}"
                )
            
            # Early stopping check based on Validation ROC-AUC
            if val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                
                # Save best checkpoint
                self.save_checkpoint(self.best_checkpoint_path, epoch=epoch)
            else:
                self.epochs_without_improvement += 1
                
                if self.epochs_without_improvement >= self.early_stopping_patience:
                    print(
                        f"\nEarly stopping triggered at epoch {epoch+1}. "
                        f"No improvement in Validation ROC-AUC for {self.early_stopping_patience} epochs."
                    )
                    break
        
        t_end = time.time()
        self.history["duration_seconds"] = t_end - t_start
        
        # Load best model
        self.load_checkpoint(self.best_checkpoint_path)
        
        # Evaluate on test set
        test_metrics = self.evaluate(self.test_loader)
        self.history["test_roc_auc"] = test_metrics["roc_auc"]
        
        print(f"\nBest validation ROC-AUC: {self.best_val_auc:.6f}")
        print(f"Test ROC-AUC: {test_metrics['roc_auc']:.6f}")
        
        return self.history


def plot_score_distribution(
    probs: np.ndarray,
    labels: np.ndarray,
    task_name: str,
    output_path: str,
) -> None:
    """Plot score distribution for signal and background.
    
    Args:
        probs: Model predicted probabilities (n_samples,)
        labels: True labels (n_samples,) with values 0 or 1
        task_name: Name of the task (e.g. 'EW_vs_Background')
        output_path: Path to save the PDF plot
    """
    if task_name == "EW_vs_Background":
        xlabel = r"ParT$_{W^{\pm}W^{\pm}}$ Score"
        sig_label = r"$W^{\pm}W^{\pm}\text{-EW}$"
        bg_label = r"Backgrounds"
    elif task_name == "PolState_LL_vs_LT_TT":
        xlabel = r"ParT$_{\mathrm{pol}}$ Score"
        sig_label = r"$W_{\mathrm{L}}^{\pm}W_{\mathrm{L}}^{\pm}\text{-EW}$"
        bg_label = r"$W_{\mathrm{L}}^{\pm}W_{\mathrm{T}}^{\pm}\text{-EW} + W_{\mathrm{T}}^{\pm}W_{\mathrm{T}}^{\pm}\text{-EW}$"
    elif task_name == "PolState_LL_LT_vs_TT":
        xlabel = r"ParT$_{\mathrm{pol}}$ Score"
        sig_label = r"$W_{\mathrm{L}}^{\pm}W_{\mathrm{L}}^{\pm}\text{-EW} + W_{\mathrm{L}}^{\pm}W_{\mathrm{T}}^{\pm}\text{-EW}$"
        bg_label = r"$W_{\mathrm{T}}^{\pm}W_{\mathrm{T}}^{\pm}\text{-EW}$"
    else:
        xlabel = f"ParT Score ({task_name})"
        sig_label = "Signal"
        bg_label = "Background"
        
    probs_bg = probs[labels == 0]
    probs_sg = probs[labels == 1]
    
    bins = np.linspace(0.0, 1.0, 21)
    
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    
    ax.hist(
        probs_sg,
        bins=bins,
        range=(0, 1),
        density=True,
        histtype="step",
        linewidth=2.0,
        color="#E63928",
        linestyle="solid",
        label=sig_label
    )
    
    ax.hist(
        probs_bg,
        bins=bins,
        range=(0, 1),
        density=True,
        histtype="step",
        linewidth=2.0,
        color="#3378FF",
        linestyle="dashed",
        label=bg_label
    )
        
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalized events")
    ax.tick_params(axis="both", which="major", direction="in", length=8, width=1.2, top=True, right=True)
    ax.tick_params(axis="both", which="minor", direction="in", length=4, width=1.0, top=True, right=True)
    ax.minorticks_on()
    ax.legend(frameon=False)

    fig.savefig(output_path, format="pdf")
    print(f"Saved score distribution plot to {output_path}")
    plt.close(fig)


class MultiHeadTrainer:
    """Training orchestrator for Multi-Head Particle Transformer (ParT) model.
    
    Jointly trains EW vs BG (Head 1) and Polarization LL vs LT+TT (Head 2)
    using Masked Loss for samples without polarization definitions.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device = torch.device("cpu"),
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
        warmup_epochs: int = 5,
        optimizer_type: str = "AdamW",
        loss_weight_pol: float = 1.0,
        max_epochs: int = 200,
        early_stopping_patience: int = 20,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.loss_weight_pol = loss_weight_pol

        self.score_dim_pol = getattr(self.model, "score_dim_pol", 1)
        if hasattr(self.model, "final_layer_pol"):
            self.score_dim_pol = self.model.final_layer_pol.out_features

        # Optimizer (Support AdamW or Adam)
        if optimizer_type.lower() == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )

        # Warmup and LR Scheduler
        self.warmup_start_lr = 1e-6
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(max_epochs - self.warmup_epochs, 1),
            eta_min=1e-6
        )

        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = checkpoint_dir
        self.best_checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")

        self.history = {
            "train_loss": [],
            "train_loss_ew": [],
            "train_loss_pol": [],
            "train_ew_auc": [],
            "train_pol_auc": [],
            "train_pol_ll_auc": [],
            "train_pol_lx_auc": [],
            "train_mean_auc": [],
            "val_loss": [],
            "val_loss_ew": [],
            "val_loss_pol": [],
            "val_ew_auc": [],
            "val_pol_auc": [],
            "val_pol_ll_auc": [],
            "val_pol_lx_auc": [],
            "val_mean_auc": [],
            "test_ew_auc": None,
            "test_pol_auc": None,
            "test_pol_ll_auc": None,
            "test_pol_lx_auc": None,
            "test_mean_auc": None,
        }

        self.best_val_loss = float("inf")
        self.best_val_auc = -1.0
        self.epochs_without_improvement = 0

    def train_epoch(self) -> Tuple[float, float, float, float, float, float, float, float]:
        self.model.train()

        all_logits_ew = []
        all_labels_ew = []
        all_weights_ew = []

        all_logits_pol = []
        all_labels_pol = []
        all_weights_pol = []

        total_loss_ew = 0.0
        total_loss_pol = 0.0
        total_weight_ew = 0.0
        total_weight_pol = 0.0

        bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        ce_loss = nn.CrossEntropyLoss(reduction='none')

        for batch_features, batch_labels, batch_weights, batch_event_ids in self.train_loader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = batch_weights.to(self.device)

            labels_ew = batch_labels[:, 0]
            labels_pol = batch_labels[:, 1]

            logits_ew, logits_pol = self.model(batch_features)
            logits_ew_sq = logits_ew.squeeze(-1)

            # 1. EW vs BG Loss (all events)
            loss_ew_unreduced = bce_loss(logits_ew_sq, labels_ew.float())
            w_ew = batch_weights.float()
            w_sum_ew = w_ew.sum().clamp(min=1e-12)
            weighted_loss_ew = (loss_ew_unreduced * w_ew).sum()
            loss_ew = weighted_loss_ew / w_sum_ew

            total_loss_ew += weighted_loss_ew.item()
            total_weight_ew += w_sum_ew.item()

            # 2. Polarization Loss (only events with labels_pol >= 0)
            mask_pol = (labels_pol >= 0)
            if mask_pol.any():
                w_pol = batch_weights[mask_pol].float()
                y_pol = labels_pol[mask_pol]

                if self.score_dim_pol == 3:
                    logits_pol_sub = logits_pol[mask_pol]  # (M, 3)
                    y_pol_long = y_pol.long()

                    # 3-class intra-head weight rebalancing
                    w_sums = [w_pol[y_pol_long == c].sum() for c in range(3)]
                    valid_sums = [s for s in w_sums if s > 0]
                    if len(valid_sums) > 1:
                        target_sum = sum(valid_sums) / float(len(valid_sums))
                        scale0 = (target_sum / w_sums[0]) if w_sums[0] > 0 else 1.0
                        scale1 = (target_sum / w_sums[1]) if w_sums[1] > 0 else 1.0
                        scale2 = (target_sum / w_sums[2]) if w_sums[2] > 0 else 1.0
                        w_pol_rebalanced = torch.where(y_pol_long == 0, w_pol * scale0,
                                           torch.where(y_pol_long == 1, w_pol * scale1,
                                           torch.where(y_pol_long == 2, w_pol * scale2, w_pol)))
                    else:
                        w_pol_rebalanced = w_pol

                    w_sum_pol = w_pol_rebalanced.sum().clamp(min=1e-12)
                    loss_pol_unreduced = ce_loss(logits_pol_sub, y_pol_long)
                    weighted_loss_pol = (loss_pol_unreduced * w_pol_rebalanced).sum()
                    loss_pol = weighted_loss_pol / w_sum_pol

                    total_loss_pol += weighted_loss_pol.item()
                    total_weight_pol += w_sum_pol.item()

                    all_logits_pol.append(logits_pol_sub.detach().cpu().numpy())
                    all_labels_pol.append(y_pol.cpu().numpy())
                    all_weights_pol.append(w_pol.cpu().numpy())
                else:
                    logits_pol_sq = logits_pol.squeeze(-1)
                    logits_pol_sub = logits_pol_sq[mask_pol]
                    y_pol_f = y_pol.float()

                    mask_ll = (y_pol_f == 1.0)
                    mask_tx = (y_pol_f == 0.0)
                    w_ll_sum = w_pol[mask_ll].sum()
                    w_tx_sum = w_pol[mask_tx].sum()

                    if w_ll_sum > 0 and w_tx_sum > 0:
                        target_sum = 0.5 * (w_ll_sum + w_tx_sum)
                        scale_ll = target_sum / w_ll_sum
                        scale_tx = target_sum / w_tx_sum
                        w_pol_rebalanced = torch.where(mask_ll, w_pol * scale_ll, w_pol * scale_tx)
                    else:
                        w_pol_rebalanced = w_pol

                    w_sum_pol = w_pol_rebalanced.sum().clamp(min=1e-12)
                    loss_pol_unreduced = bce_loss(logits_pol_sub, y_pol_f)
                    weighted_loss_pol = (loss_pol_unreduced * w_pol_rebalanced).sum()
                    loss_pol = weighted_loss_pol / w_sum_pol

                    total_loss_pol += weighted_loss_pol.item()
                    total_weight_pol += w_sum_pol.item()

                    all_logits_pol.append(logits_pol_sub.detach().cpu().numpy())
                    all_labels_pol.append(y_pol.cpu().numpy())
                    all_weights_pol.append(w_pol.cpu().numpy())
            else:
                loss_pol = torch.tensor(0.0, device=self.device)

            total_batch_loss = loss_ew + self.loss_weight_pol * loss_pol

            self.optimizer.zero_grad()
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            all_logits_ew.append(logits_ew_sq.detach().cpu().numpy())
            all_labels_ew.append(labels_ew.cpu().numpy())
            all_weights_ew.append(w_ew.cpu().numpy())

        avg_loss_ew = total_loss_ew / max(total_weight_ew, 1e-12)
        avg_loss_pol = total_loss_pol / max(total_weight_pol, 1e-12) if total_weight_pol > 0 else 0.0
        avg_total_loss = avg_loss_ew + self.loss_weight_pol * avg_loss_pol

        all_logits_ew = np.concatenate(all_logits_ew)
        all_labels_ew = np.concatenate(all_labels_ew)
        all_weights_ew = np.concatenate(all_weights_ew)
        ew_auc = compute_roc_auc(all_logits_ew, all_labels_ew, all_weights_ew)

        if len(all_logits_pol) > 0:
            all_logits_pol = np.concatenate(all_logits_pol)
            all_labels_pol = np.concatenate(all_labels_pol)
            all_weights_pol = np.concatenate(all_weights_pol)

            if self.score_dim_pol == 3:
                exp_logits = np.exp(all_logits_pol - np.max(all_logits_pol, axis=-1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
                probs_ll = probs[:, 0]
                probs_lx = probs[:, 0] + probs[:, 1]

                label_ll = (all_labels_pol == 0).astype(int)
                w_ll = balance_signal_background_weights(label_ll, all_weights_pol)
                pol_ll_auc = compute_roc_auc(probs_ll, label_ll, w_ll)

                label_lx = (all_labels_pol <= 1).astype(int)
                w_lx = balance_signal_background_weights(label_lx, all_weights_pol)
                pol_lx_auc = compute_roc_auc(probs_lx, label_lx, w_lx)

                pol_auc = (pol_ll_auc + pol_lx_auc) / 2.0
            else:
                all_weights_pol_balanced = balance_signal_background_weights(all_labels_pol, all_weights_pol)
                pol_auc = compute_roc_auc(all_logits_pol, all_labels_pol, all_weights_pol_balanced)
                pol_ll_auc = pol_auc
                pol_lx_auc = 0.5
        else:
            pol_auc = 0.5
            pol_ll_auc = 0.5
            pol_lx_auc = 0.5

        mean_auc = (ew_auc + pol_auc) / 2.0
        return avg_total_loss, avg_loss_ew, avg_loss_pol, ew_auc, pol_auc, mean_auc, pol_ll_auc, pol_lx_auc

    @torch.no_grad()
    def validate(self) -> Tuple[float, float, float, float, float, float, float, float]:
        self.model.eval()

        all_logits_ew = []
        all_labels_ew = []
        all_weights_ew = []

        all_logits_pol = []
        all_labels_pol = []
        all_weights_pol = []

        total_loss_ew = 0.0
        total_loss_pol = 0.0
        total_weight_ew = 0.0
        total_weight_pol = 0.0

        bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        ce_loss = nn.CrossEntropyLoss(reduction='none')

        for batch_features, batch_labels, batch_weights, batch_event_ids in self.val_loader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = batch_weights.to(self.device)

            labels_ew = batch_labels[:, 0]
            labels_pol = batch_labels[:, 1]

            logits_ew, logits_pol = self.model(batch_features)
            logits_ew_sq = logits_ew.squeeze(-1)

            loss_ew_unreduced = bce_loss(logits_ew_sq, labels_ew.float())
            w_ew = batch_weights.float()
            w_sum_ew = w_ew.sum().clamp(min=1e-12)
            weighted_loss_ew = (loss_ew_unreduced * w_ew).sum()

            total_loss_ew += weighted_loss_ew.item()
            total_weight_ew += w_sum_ew.item()

            mask_pol = (labels_pol >= 0)
            if mask_pol.any():
                w_pol = batch_weights[mask_pol].float()
                y_pol = labels_pol[mask_pol]

                if self.score_dim_pol == 3:
                    logits_pol_sub = logits_pol[mask_pol]
                    y_pol_long = y_pol.long()

                    w_sums = [w_pol[y_pol_long == c].sum() for c in range(3)]
                    valid_sums = [s for s in w_sums if s > 0]
                    if len(valid_sums) > 1:
                        target_sum = sum(valid_sums) / float(len(valid_sums))
                        scale0 = (target_sum / w_sums[0]) if w_sums[0] > 0 else 1.0
                        scale1 = (target_sum / w_sums[1]) if w_sums[1] > 0 else 1.0
                        scale2 = (target_sum / w_sums[2]) if w_sums[2] > 0 else 1.0
                        w_pol_rebalanced = torch.where(y_pol_long == 0, w_pol * scale0,
                                           torch.where(y_pol_long == 1, w_pol * scale1,
                                           torch.where(y_pol_long == 2, w_pol * scale2, w_pol)))
                    else:
                        w_pol_rebalanced = w_pol

                    w_sum_pol = w_pol_rebalanced.sum().clamp(min=1e-12)
                    loss_pol_unreduced = ce_loss(logits_pol_sub, y_pol_long)
                    weighted_loss_pol = (loss_pol_unreduced * w_pol_rebalanced).sum()

                    total_loss_pol += weighted_loss_pol.item()
                    total_weight_pol += w_sum_pol.item()

                    all_logits_pol.append(logits_pol_sub.cpu().numpy())
                    all_labels_pol.append(y_pol.cpu().numpy())
                    all_weights_pol.append(w_pol.cpu().numpy())
                else:
                    logits_pol_sq = logits_pol.squeeze(-1)
                    logits_pol_sub = logits_pol_sq[mask_pol]
                    y_pol_f = y_pol.float()

                    mask_ll = (y_pol_f == 1.0)
                    mask_tx = (y_pol_f == 0.0)
                    w_ll_sum = w_pol[mask_ll].sum()
                    w_tx_sum = w_pol[mask_tx].sum()

                    if w_ll_sum > 0 and w_tx_sum > 0:
                        target_sum = 0.5 * (w_ll_sum + w_tx_sum)
                        scale_ll = target_sum / w_ll_sum
                        scale_tx = target_sum / w_tx_sum
                        w_pol_rebalanced = torch.where(mask_ll, w_pol * scale_ll, w_pol * scale_tx)
                    else:
                        w_pol_rebalanced = w_pol

                    w_sum_pol = w_pol_rebalanced.sum().clamp(min=1e-12)
                    loss_pol_unreduced = bce_loss(logits_pol_sub, y_pol_f)
                    weighted_loss_pol = (loss_pol_unreduced * w_pol_rebalanced).sum()

                    total_loss_pol += weighted_loss_pol.item()
                    total_weight_pol += w_sum_pol.item()

                    all_logits_pol.append(logits_pol_sub.cpu().numpy())
                    all_labels_pol.append(y_pol.cpu().numpy())
                    all_weights_pol.append(w_pol.cpu().numpy())

            all_logits_ew.append(logits_ew_sq.cpu().numpy())
            all_labels_ew.append(labels_ew.cpu().numpy())
            all_weights_ew.append(w_ew.cpu().numpy())

        avg_loss_ew = total_loss_ew / max(total_weight_ew, 1e-12)
        avg_loss_pol = total_loss_pol / max(total_weight_pol, 1e-12) if total_weight_pol > 0 else 0.0
        avg_total_loss = avg_loss_ew + self.loss_weight_pol * avg_loss_pol

        all_logits_ew = np.concatenate(all_logits_ew)
        all_labels_ew = np.concatenate(all_labels_ew)
        all_weights_ew = np.concatenate(all_weights_ew)
        ew_auc = compute_roc_auc(all_logits_ew, all_labels_ew, all_weights_ew)

        if len(all_logits_pol) > 0:
            all_logits_pol = np.concatenate(all_logits_pol)
            all_labels_pol = np.concatenate(all_labels_pol)
            all_weights_pol = np.concatenate(all_weights_pol)

            if self.score_dim_pol == 3:
                exp_logits = np.exp(all_logits_pol - np.max(all_logits_pol, axis=-1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
                probs_ll = probs[:, 0]
                probs_lx = probs[:, 0] + probs[:, 1]

                label_ll = (all_labels_pol == 0).astype(int)
                w_ll = balance_signal_background_weights(label_ll, all_weights_pol)
                pol_ll_auc = compute_roc_auc(probs_ll, label_ll, w_ll)

                label_lx = (all_labels_pol <= 1).astype(int)
                w_lx = balance_signal_background_weights(label_lx, all_weights_pol)
                pol_lx_auc = compute_roc_auc(probs_lx, label_lx, w_lx)

                pol_auc = (pol_ll_auc + pol_lx_auc) / 2.0
            else:
                all_weights_pol_balanced = balance_signal_background_weights(all_labels_pol, all_weights_pol)
                pol_auc = compute_roc_auc(all_logits_pol, all_labels_pol, all_weights_pol_balanced)
                pol_ll_auc = pol_auc
                pol_lx_auc = 0.5
        else:
            pol_auc = 0.5
            pol_ll_auc = 0.5
            pol_lx_auc = 0.5

        mean_auc = (ew_auc + pol_auc) / 2.0
        return avg_total_loss, avg_loss_ew, avg_loss_pol, ew_auc, pol_auc, mean_auc, pol_ll_auc, pol_lx_auc

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, Any]:
        """Evaluate model on a given data split."""
        self.model.eval()

        all_logits_ew = []
        all_labels_ew = []
        all_weights_ew = []

        all_logits_pol = []
        all_labels_pol = []
        all_weights_pol = []

        for batch_features, batch_labels, batch_weights, batch_event_ids in loader:
            batch_features = batch_features.to(self.device)
            logits_ew, logits_pol = self.model(batch_features)

            labels_ew = batch_labels[:, 0]
            labels_pol = batch_labels[:, 1]

            all_logits_ew.append(logits_ew.squeeze(-1).cpu().numpy())
            all_labels_ew.append(labels_ew.numpy())
            all_weights_ew.append(batch_weights.numpy())

            mask_pol = (labels_pol >= 0).numpy()
            if mask_pol.any():
                if self.score_dim_pol == 3:
                    all_logits_pol.append(logits_pol.cpu().numpy()[mask_pol])
                else:
                    all_logits_pol.append(logits_pol.squeeze(-1).cpu().numpy()[mask_pol])
                all_labels_pol.append(labels_pol.numpy()[mask_pol])
                all_weights_pol.append(batch_weights.numpy()[mask_pol])

        all_logits_ew = np.concatenate(all_logits_ew)
        all_labels_ew = np.concatenate(all_labels_ew)
        all_weights_ew = np.concatenate(all_weights_ew)
        ew_metrics = compute_metrics(all_logits_ew, all_labels_ew, all_weights_ew)

        pol_ll_auc = 0.5
        pol_lx_auc = 0.5
        if len(all_logits_pol) > 0:
            all_logits_pol = np.concatenate(all_logits_pol)
            all_labels_pol = np.concatenate(all_labels_pol)
            all_weights_pol = np.concatenate(all_weights_pol)

            if self.score_dim_pol == 3:
                exp_logits = np.exp(all_logits_pol - np.max(all_logits_pol, axis=-1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
                probs_ll = probs[:, 0]
                probs_lx = probs[:, 0] + probs[:, 1]

                label_ll = (all_labels_pol == 0).astype(int)
                w_ll = balance_signal_background_weights(label_ll, all_weights_pol)
                pol_ll_auc = compute_roc_auc(probs_ll, label_ll, w_ll)

                label_lx = (all_labels_pol <= 1).astype(int)
                w_lx = balance_signal_background_weights(label_lx, all_weights_pol)
                pol_lx_auc = compute_roc_auc(probs_lx, label_lx, w_lx)

                pol_auc = (pol_ll_auc + pol_lx_auc) / 2.0
                pol_metrics = {
                    "roc_auc": pol_auc,
                    "pol_ll_auc": pol_ll_auc,
                    "pol_lx_auc": pol_lx_auc,
                }
            else:
                all_weights_pol_balanced = balance_signal_background_weights(all_labels_pol, all_weights_pol)
                pol_metrics = compute_metrics(all_logits_pol, all_labels_pol, all_weights_pol_balanced)
                pol_ll_auc = pol_metrics["roc_auc"]
                pol_lx_auc = 0.5
                pol_metrics["pol_ll_auc"] = pol_ll_auc
                pol_metrics["pol_lx_auc"] = pol_lx_auc
        else:
            pol_metrics = {"roc_auc": 0.5, "pol_ll_auc": 0.5, "pol_lx_auc": 0.5, "accuracy": 0.0}

        return {
            "ew_roc_auc": ew_metrics["roc_auc"],
            "pol_roc_auc": pol_metrics["roc_auc"],
            "pol_ll_auc": pol_ll_auc,
            "pol_lx_auc": pol_lx_auc,
            "mean_roc_auc": (ew_metrics["roc_auc"] + pol_metrics["roc_auc"]) / 2.0,
            "ew_metrics": ew_metrics,
            "pol_metrics": pol_metrics,
        }

    @torch.no_grad()
    def get_predictions(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        """Get model predictions (probabilities), labels, and weights for both heads."""
        self.model.eval()

        all_logits_ew = []
        all_logits_pol = []
        all_labels_ew = []
        all_labels_pol = []
        all_weights = []

        for batch_features, batch_labels, batch_weights, batch_event_ids in loader:
            batch_features = batch_features.to(self.device)
            logits_ew, logits_pol = self.model(batch_features)

            all_logits_ew.append(logits_ew.squeeze(-1).cpu().numpy())
            if self.score_dim_pol == 3:
                all_logits_pol.append(logits_pol.cpu().numpy())
            else:
                all_logits_pol.append(logits_pol.squeeze(-1).cpu().numpy())
            all_labels_ew.append(batch_labels[:, 0].numpy())
            all_labels_pol.append(batch_labels[:, 1].numpy())
            all_weights.append(batch_weights.numpy())

        logits_ew = np.concatenate(all_logits_ew)
        logits_pol = np.concatenate(all_logits_pol)
        labels_ew = np.concatenate(all_labels_ew)
        labels_pol = np.concatenate(all_labels_pol)
        weights = np.concatenate(all_weights)

        probs_ew = 1.0 / (1.0 + np.exp(-logits_ew))
        if self.score_dim_pol == 3:
            exp_logits = np.exp(logits_pol - np.max(logits_pol, axis=-1, keepdims=True))
            probs_pol = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
            probs_ll = probs_pol[:, 0]
            probs_lx = probs_pol[:, 0] + probs_pol[:, 1]
        else:
            probs_pol = 1.0 / (1.0 + np.exp(-logits_pol))
            probs_ll = probs_pol
            probs_lx = np.zeros_like(probs_pol)

        return {
            "probs_ew": probs_ew,
            "probs_pol": probs_pol,
            "probs_ll": probs_ll,
            "probs_lx": probs_lx,
            "labels_ew": labels_ew,
            "labels_pol": labels_pol,
            "weights": weights,
        }

    def save_checkpoint(self, checkpoint_path: str, epoch: Optional[int] = None) -> None:
        torch.save(self.model.state_dict(), checkpoint_path)
        if epoch is not None:
            print(f"Saved checkpoint to {checkpoint_path} (Epoch {epoch + 1})")
        else:
            print(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=True))
        print(f"Loaded checkpoint from {checkpoint_path}")

    def train(self) -> Dict:
        """Full training loop with early stopping based on Validation Mean AUC."""
        print(f"Starting Multi-Head ParT training for {self.max_epochs} epochs...")
        print(f"Loss weight (Polarization): {self.loss_weight_pol} | Polarization Score Dim: {self.score_dim_pol}")
        print(f"Early stopping patience: {self.early_stopping_patience} epochs (Criterion: Validation Mean AUC)\n")

        t_start = time.time()

        for epoch in range(self.max_epochs):
            if epoch < self.warmup_epochs:
                lr = self.warmup_start_lr + (self.learning_rate - self.warmup_start_lr) * (epoch / self.warmup_epochs)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr

            train_loss, train_l_ew, train_l_pol, train_ew_auc, train_pol_auc, train_mean_auc, tr_pol_ll_auc, tr_pol_lx_auc = self.train_epoch()
            val_loss, val_l_ew, val_l_pol, val_ew_auc, val_pol_auc, val_mean_auc, val_pol_ll_auc, val_pol_lx_auc = self.validate()

            if epoch >= self.warmup_epochs:
                self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["train_loss_ew"].append(train_l_ew)
            self.history["train_loss_pol"].append(train_l_pol)
            self.history["train_ew_auc"].append(train_ew_auc)
            self.history["train_pol_auc"].append(train_pol_auc)
            self.history["train_pol_ll_auc"].append(tr_pol_ll_auc)
            self.history["train_pol_lx_auc"].append(tr_pol_lx_auc)
            self.history["train_mean_auc"].append(train_mean_auc)

            self.history["val_loss"].append(val_loss)
            self.history["val_loss_ew"].append(val_l_ew)
            self.history["val_loss_pol"].append(val_l_pol)
            self.history["val_ew_auc"].append(val_ew_auc)
            self.history["val_pol_auc"].append(val_pol_auc)
            self.history["val_pol_ll_auc"].append(val_pol_ll_auc)
            self.history["val_pol_lx_auc"].append(val_pol_lx_auc)
            self.history["val_mean_auc"].append(val_mean_auc)

            if epoch == 0 or (epoch + 1) % 10 == 0 or self.max_epochs <= 10:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"Epoch {epoch+1:3d} | LR: {current_lr:.2e} | "
                    f"TrLoss: {train_loss:.4f} (EW:{train_l_ew:.4f}, Pol:{train_l_pol:.4f}) | "
                    f"TrAUC: EW:{train_ew_auc:.4f}, Pol:{train_pol_auc:.4f} (LL:{tr_pol_ll_auc:.4f}, LX:{tr_pol_lx_auc:.4f}) | "
                    f"ValLoss: {val_loss:.4f} | ValAUC: EW:{val_ew_auc:.4f}, Pol:{val_pol_auc:.4f}"
                )

            # Early stopping check based on Validation Mean AUC
            if val_mean_auc > self.best_val_auc:
                self.best_val_auc = val_mean_auc
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self.save_checkpoint(self.best_checkpoint_path, epoch=epoch)
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.early_stopping_patience:
                    print(
                        f"\nEarly stopping triggered at epoch {epoch+1}. "
                        f"No improvement in Validation Mean AUC for {self.early_stopping_patience} epochs."
                    )
                    break

        t_end = time.time()
        self.history["duration_seconds"] = t_end - t_start

        # Load best checkpoint
        self.load_checkpoint(self.best_checkpoint_path)

        test_eval = self.evaluate(self.test_loader)
        self.history["test_ew_auc"] = test_eval["ew_roc_auc"]
        self.history["test_pol_auc"] = test_eval["pol_roc_auc"]
        self.history["test_pol_ll_auc"] = test_eval["pol_ll_auc"]
        self.history["test_pol_lx_auc"] = test_eval["pol_lx_auc"]
        self.history["test_mean_auc"] = test_eval["mean_roc_auc"]

        print(f"\nBest validation Mean AUC: {self.best_val_auc:.6f} (Loss: {self.best_val_loss:.6f})")
        print(f"Test Evaluation -> EW AUC: {test_eval['ew_roc_auc']:.6f} | Pol LL AUC: {test_eval['pol_ll_auc']:.6f} | Pol LX AUC: {test_eval['pol_lx_auc']:.6f} | Mean AUC: {test_eval['mean_roc_auc']:.6f}")

        return self.history


def plot_multihead_history(history: Dict, output_dir: str) -> None:
    """Plot multi-head loss and AUC histories."""
    epochs = range(1, len(history["train_loss"]) + 1)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Loss History
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.plot(epochs, history["train_loss"], label="Train Total Loss", color="#1f77b4", linestyle="solid")
    ax.plot(epochs, history["val_loss"], label="Val Total Loss", color="#1f77b4", linestyle="dashed")
    ax.plot(epochs, history["train_loss_ew"], label="Train EW Loss", color="#2ca02c", linestyle="dotted")
    ax.plot(epochs, history["val_loss_ew"], label="Val EW Loss", color="#2ca02c", linestyle="--")
    ax.plot(epochs, history["train_loss_pol"], label="Train Pol Loss", color="#d62728", linestyle="dotted")
    ax.plot(epochs, history["val_loss_pol"], label="Val Pol Loss", color="#d62728", linestyle="--")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Loss")
    ax.set_title("Multi-Head Loss History")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    loss_path = os.path.join(output_dir, "multihead_loss_history.pdf")
    fig.savefig(loss_path, format="pdf")
    plt.close(fig)

    # 2. AUC History
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.plot(epochs, history["train_ew_auc"], label="Train EW AUC", color="#2ca02c", linestyle="solid")
    ax.plot(epochs, history["val_ew_auc"], label="Val EW AUC", color="#2ca02c", linestyle="dashed")
    ax.plot(epochs, history["train_pol_auc"], label="Train Pol AUC", color="#d62728", linestyle="solid")
    ax.plot(epochs, history["val_pol_auc"], label="Val Pol AUC", color="#d62728", linestyle="dashed")
    ax.plot(epochs, history["val_mean_auc"], label="Val Mean AUC (Checkpoint)", color="#1f77b4", linewidth=2.0)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Multi-Head ROC-AUC History")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    auc_path = os.path.join(output_dir, "multihead_auc_history.pdf")
    fig.savefig(auc_path, format="pdf")
    plt.close(fig)
    print(f"Saved multihead history plots to {output_dir}")

