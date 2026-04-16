"""
evaluation.py
─────────────
Model evaluation for fraud detection.

Why PR-AUC and not ROC-AUC?
----------------------------
On highly imbalanced datasets (fraud rate ~0.17%) ROC-AUC is optimistic.
A model that scores 0.99 AUC can still let through 80% of fraud if it
anchors on the majority class.  PR-AUC (Average Precision) rewards
precision at high-recall operating points — which is what a fraud
system actually needs.

Threshold selection
-------------------
The optimal threshold is NOT 0.5.  We compute it two ways:
  1. F-beta (β=2): penalises false negatives 4× more than false positives.
  2. Cost-based: uses the business cost matrix to find the threshold
     that minimises total expected loss.

Cost matrix
-----------
  false_negative_cost : cost of a missed fraud (default $500)
  false_positive_cost : cost of blocking a legitimate transaction ($10)
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

# ── colour palette ──────────────────────────────────────────────────── #
PALETTE = {
    "logistic_regression": "#4C72B0",
    "xgboost":             "#DD8452",
    "lightgbm":            "#55A868",
    "isolation_forest":    "#C44E52",
}


class ModelEvaluator:
    """Evaluate, compare, and visualise model performance."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.ec = self.cfg["evaluation"]
        self.figures_path = self.cfg["reports"]["figures_path"]
        os.makedirs(self.figures_path, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Core metrics                                                         #
    # ------------------------------------------------------------------ #

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Compute the full metric suite for a single model.

        Parameters
        ----------
        y_true     : Binary ground-truth labels.
        y_score    : Predicted fraud probabilities.
        threshold  : Operating threshold (if None, uses cost-optimised).
        """
        pr_auc = average_precision_score(y_true, y_score)
        roc_auc = roc_auc_score(y_true, y_score)

        if threshold is None:
            threshold = self.optimise_threshold_cost(y_true, y_score)

        y_pred = (y_score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        f1        = f1_score(y_true, y_pred, zero_division=0)
        f2        = fbeta_score(y_true, y_pred, beta=2, zero_division=0)

        fn_cost = self.ec["cost_matrix"]["false_negative_cost"]
        fp_cost = self.ec["cost_matrix"]["false_positive_cost"]
        total_cost = fn * fn_cost + fp * fp_cost

        return {
            "pr_auc":      round(pr_auc, 4),
            "roc_auc":     round(roc_auc, 4),
            "precision":   round(precision, 4),
            "recall":      round(recall, 4),
            "f1":          round(f1, 4),
            "f2":          round(f2, 4),
            "threshold":   round(threshold, 4),
            "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn),
            "total_cost":  int(total_cost),
        }

    def evaluate_all(
        self,
        scores: Dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> pd.DataFrame:
        """
        Evaluate all models and return a ranked comparison DataFrame.
        """
        results = {}
        for name, y_score in scores.items():
            results[name] = self.compute_metrics(y_true, y_score)
            logger.info(
                "[%s] PR-AUC=%.4f | Recall=%.4f | F2=%.4f | Cost=$%d",
                name,
                results[name]["pr_auc"],
                results[name]["recall"],
                results[name]["f2"],
                results[name]["total_cost"],
            )
        df = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
        return df

    # ------------------------------------------------------------------ #
    # Threshold optimisation                                               #
    # ------------------------------------------------------------------ #

    def optimise_threshold_fbeta(
        self, y_true: np.ndarray, y_score: np.ndarray, beta: float = 2.0
    ) -> float:
        """Return the threshold maximising F-beta score."""
        thresholds = np.linspace(0.01, 0.99, 200)
        best_score, best_thresh = -1.0, 0.5
        for t in thresholds:
            y_pred = (y_score >= t).astype(int)
            score = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
            if score > best_score:
                best_score, best_thresh = score, t
        return best_thresh

    def optimise_threshold_cost(
        self, y_true: np.ndarray, y_score: np.ndarray
    ) -> float:
        """Return the threshold minimising expected business cost."""
        fn_cost = self.ec["cost_matrix"]["false_negative_cost"]
        fp_cost = self.ec["cost_matrix"]["false_positive_cost"]
        thresholds = np.linspace(0.001, 0.999, 500)
        best_cost, best_thresh = float("inf"), 0.5
        for t in thresholds:
            y_pred = (y_score >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            cost = fn * fn_cost + fp * fp_cost
            if cost < best_cost:
                best_cost, best_thresh = cost, t
        logger.info(
            "Cost-optimal threshold: %.4f  (expected cost: $%d)",
            best_thresh, int(best_cost),
        )
        return best_thresh

    # ------------------------------------------------------------------ #
    # Visualisations                                                       #
    # ------------------------------------------------------------------ #

    def plot_pr_curves(
        self,
        scores: Dict[str, np.ndarray],
        y_true: np.ndarray,
        save: bool = True,
    ) -> plt.Figure:
        """Precision-Recall curves for all models on one plot."""
        fig, ax = plt.subplots(figsize=(8, 6))
        baseline = y_true.mean()
        ax.axhline(baseline, color="grey", linestyle="--",
                   label=f"Random baseline (AP={baseline:.4f})")

        for name, y_score in scores.items():
            precision, recall, _ = precision_recall_curve(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
            ax.plot(recall, precision, lw=2,
                    color=PALETTE.get(name, "black"),
                    label=f"{name} (AP={ap:.4f})")

        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.figures_path, "pr_curves.png")
            fig.savefig(path, dpi=150)
            logger.info("Saved → %s", path)
        return fig

    def plot_roc_curves(
        self,
        scores: Dict[str, np.ndarray],
        y_true: np.ndarray,
        save: bool = True,
    ) -> plt.Figure:
        """ROC curves — included for completeness but not the primary metric."""
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.50)")

        for name, y_score in scores.items():
            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc = roc_auc_score(y_true, y_score)
            ax.plot(fpr, tpr, lw=2,
                    color=PALETTE.get(name, "black"),
                    label=f"{name} (AUC={auc:.4f})")

        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves — All Models\n"
                     "(Note: PR-AUC is the primary metric for this task)",
                     fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.figures_path, "roc_curves.png")
            fig.savefig(path, dpi=150)
        return fig

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        model_name: str,
        threshold: Optional[float] = None,
        save: bool = True,
    ) -> plt.Figure:
        """Annotated confusion matrix with cost labels."""
        if threshold is None:
            threshold = self.optimise_threshold_cost(y_true, y_score)
        y_pred = (y_score >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)

        fn_cost = self.ec["cost_matrix"]["false_negative_cost"]
        fp_cost = self.ec["cost_matrix"]["false_positive_cost"]
        labels = [
            [f"TN\n{cm[0,0]:,}", f"FP\n{cm[0,1]:,}\n${fp_cost}/each"],
            [f"FN\n{cm[1,0]:,}\n${fn_cost}/each", f"TP\n{cm[1,1]:,}"],
        ]

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted Legit", "Predicted Fraud"], fontsize=11)
        ax.set_yticklabels(["Actual Legit", "Actual Fraud"], fontsize=11)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, labels[i][j], ha="center", va="center",
                        fontsize=10, color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"Confusion Matrix — {model_name}\n(threshold={threshold:.3f})",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save:
            path = os.path.join(self.figures_path, f"cm_{model_name}.png")
            fig.savefig(path, dpi=150)
        return fig

    def plot_threshold_analysis(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        model_name: str,
        save: bool = True,
    ) -> plt.Figure:
        """
        Show how Precision, Recall, F2, and Cost change with threshold.
        This makes the precision-recall tradeoff explicit for stakeholders.
        """
        thresholds = np.linspace(0.001, 0.5, 300)
        fn_cost = self.ec["cost_matrix"]["false_negative_cost"]
        fp_cost = self.ec["cost_matrix"]["false_positive_cost"]

        precisions, recalls, f2s, costs = [], [], [], []
        for t in thresholds:
            y_pred = (y_score >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            precisions.append(tp / (tp + fp + 1e-9))
            recalls.append(tp / (tp + fn + 1e-9))
            f2s.append(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
            costs.append((fn * fn_cost + fp * fp_cost) / 1_000)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        ax1.plot(thresholds, precisions, label="Precision", color="#4C72B0")
        ax1.plot(thresholds, recalls, label="Recall", color="#DD8452")
        ax1.plot(thresholds, f2s, label="F2 Score", color="#55A868", lw=2.5)
        ax1.set_ylabel("Score", fontsize=12)
        ax1.set_title(f"Threshold Analysis — {model_name}", fontsize=14, fontweight="bold")
        ax1.legend(fontsize=11); ax1.grid(alpha=0.3)

        ax2.plot(thresholds, costs, color="#C44E52", lw=2)
        ax2.set_xlabel("Decision Threshold", fontsize=12)
        ax2.set_ylabel("Total Cost ($K)", fontsize=12)
        ax2.set_title("Business Cost vs. Threshold", fontsize=12)
        ax2.grid(alpha=0.3)

        opt_thresh = self.optimise_threshold_cost(y_true, y_score)
        for ax in (ax1, ax2):
            ax.axvline(opt_thresh, color="black", linestyle="--",
                       alpha=0.6, label=f"Optimal={opt_thresh:.3f}")
        ax1.legend(fontsize=10)

        plt.tight_layout()
        if save:
            path = os.path.join(self.figures_path, f"threshold_{model_name}.png")
            fig.savefig(path, dpi=150)
        return fig

    def plot_metric_comparison(
        self,
        results_df: pd.DataFrame,
        save: bool = True,
    ) -> plt.Figure:
        """Horizontal bar chart comparing all models on key metrics."""
        metrics = ["pr_auc", "recall", "f2", "precision"]
        fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
        colors = [PALETTE.get(n, "#888") for n in results_df.index]

        for ax, metric in zip(axes, metrics):
            bars = ax.barh(results_df.index, results_df[metric], color=colors)
            ax.set_xlim(0, 1)
            ax.set_title(metric.upper().replace("_", "-"), fontsize=12, fontweight="bold")
            ax.set_xlabel("Score")
            for bar, val in zip(bars, results_df[metric]):
                ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                        f"{val:.3f}", va="center", fontsize=9)
            ax.grid(axis="x", alpha=0.3)

        plt.suptitle("Model Comparison — All Metrics", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        if save:
            path = os.path.join(self.figures_path, "model_comparison.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
        return fig
