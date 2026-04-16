"""
explainability.py
─────────────────
SHAP-based model explainability for the fraud detection pipeline.

Why explainability matters in fraud
------------------------------------
Regulators (e.g. GDPR Article 22, FCRA) require that automated
decisions affecting people can be explained.  A fraud score of 0.97
is not an explanation — SHAP values are.

Three outputs are produced:
  1. Global feature importance — what drives the model overall.
  2. Summary beeswarm plot    — direction and magnitude per feature.
  3. Per-prediction waterfall — decision path for individual cases.

Model-specific explainers
--------------------------
  XGBoost / LightGBM : TreeExplainer  (exact, fast)
  Logistic Regression : LinearExplainer (exact)
  Isolation Forest    : TreeExplainer on decision_function
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

logger = logging.getLogger(__name__)


class ModelExplainer:
    """SHAP explainability wrapper for the full model suite."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.xc = self.cfg["explainability"]
        self.figures_path = self.cfg["reports"]["figures_path"]
        os.makedirs(self.figures_path, exist_ok=True)
        self._explainers: Dict[str, shap.Explainer] = {}
        self._shap_values: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ #
    # Explainer construction                                               #
    # ------------------------------------------------------------------ #

    def build_explainer(
        self,
        model_name: str,
        model: object,
        X_background: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        """
        Build and cache the appropriate SHAP explainer for a model.

        Parameters
        ----------
        model_name      : One of the four model keys.
        model           : Fitted sklearn / xgb / lgbm estimator.
        X_background    : Background dataset for KernelExplainer fallback
                          (use a representative sample, ~500 rows).
        feature_names   : Column names for labelled plots.
        """
        sample_size = self.xc["shap_sample_size"]
        idx = np.random.choice(len(X_background),
                               min(sample_size, len(X_background)),
                               replace=False)
        X_bg = X_background[idx]

        if model_name in ("xgboost", "lightgbm", "isolation_forest"):
            explainer = shap.TreeExplainer(model)
        elif model_name == "logistic_regression":
            explainer = shap.LinearExplainer(model, X_bg,
                                              feature_perturbation="correlation_dependent")
        else:
            logger.warning("Unknown model '%s', falling back to KernelExplainer.", model_name)
            predict_fn = (model.predict_proba
                          if hasattr(model, "predict_proba")
                          else model.predict)
            explainer = shap.KernelExplainer(
                lambda x: predict_fn(x)[:, 1], shap.sample(X_bg, 100)
            )

        self._explainers[model_name] = explainer
        logger.info("Built %s explainer for %s.", type(explainer).__name__, model_name)

    def compute_shap_values(
        self,
        model_name: str,
        X: np.ndarray,
        check_additivity: bool = False,
    ) -> np.ndarray:
        """
        Compute SHAP values for a sample of X.

        For tree models this is exact; for linear models it uses
        the correlation-dependent background.
        """
        explainer = self._explainers.get(model_name)
        if explainer is None:
            raise RuntimeError(f"No explainer for '{model_name}'. Call build_explainer() first.")

        sample_size = self.xc["shap_sample_size"]
        idx = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
        X_sample = X[idx]

        logger.info("Computing SHAP values for %s on %d samples …", model_name, len(X_sample))
        shap_vals = explainer.shap_values(X_sample, check_additivity=check_additivity)

        # For binary classifiers, some explainers return a list [class0, class1]
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        self._shap_values[model_name] = shap_vals
        return shap_vals

    # ------------------------------------------------------------------ #
    # Visualisations                                                       #
    # ------------------------------------------------------------------ #

    def plot_feature_importance(
        self,
        model_name: str,
        X: np.ndarray,
        feature_names: List[str],
        save: bool = True,
    ) -> plt.Figure:
        """
        Bar chart of mean absolute SHAP value per feature.
        This is the unambiguous, model-agnostic importance measure.
        """
        shap_vals = self._shap_values.get(model_name)
        if shap_vals is None:
            raise RuntimeError("Call compute_shap_values() first.")

        top_n = self.xc["top_features"]
        mean_abs = np.abs(shap_vals).mean(axis=0)
        df = pd.Series(mean_abs, index=feature_names).nlargest(top_n)

        fig, ax = plt.subplots(figsize=(9, top_n * 0.35 + 1.5))
        df[::-1].plot.barh(ax=ax, color="#4C72B0", edgecolor="white")
        ax.set_xlabel("Mean |SHAP value|  (impact on fraud score)", fontsize=12)
        ax.set_title(f"Top {top_n} Features by SHAP Importance — {model_name}",
                     fontsize=13, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.figures_path, f"shap_importance_{model_name}.png")
            fig.savefig(path, dpi=150)
            logger.info("Saved → %s", path)
        return fig

    def plot_summary_beeswarm(
        self,
        model_name: str,
        X: np.ndarray,
        feature_names: List[str],
        save: bool = True,
    ) -> None:
        """
        SHAP beeswarm (summary) plot — shows both direction and spread.
        Red = high feature value pushes toward fraud.
        Blue = low feature value pushes toward fraud.
        """
        shap_vals = self._shap_values.get(model_name)
        if shap_vals is None:
            raise RuntimeError("Call compute_shap_values() first.")

        sample_size = self.xc["shap_sample_size"]
        idx = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
        X_sample = X[idx]

        fig = plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_vals, X_sample,
            feature_names=feature_names,
            max_display=self.xc["top_features"],
            show=False,
            plot_type="dot",
        )
        plt.title(f"SHAP Summary — {model_name}", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save:
            path = os.path.join(self.figures_path, f"shap_beeswarm_{model_name}.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            logger.info("Saved → %s", path)
        plt.close()

    def plot_waterfall(
        self,
        model_name: str,
        X: np.ndarray,
        feature_names: List[str],
        sample_idx: int = 0,
        save: bool = True,
    ) -> None:
        """
        Waterfall plot for a single prediction.
        Shows exactly which features drove THIS transaction to be flagged.

        Use cases
        ---------
        * Explaining a declined transaction to a customer service agent.
        * Audit trail for regulatory review.
        * Debugging model decisions during development.
        """
        explainer = self._explainers.get(model_name)
        if explainer is None:
            raise RuntimeError("Call build_explainer() first.")

        shap_explanation = explainer(X[sample_idx : sample_idx + 1])
        if hasattr(shap_explanation, "values") and len(shap_explanation.values.shape) == 3:
            # Multi-output tree — select positive class
            shap_explanation = shap_explanation[:, :, 1]

        shap_explanation.feature_names = feature_names
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_explanation[0], max_display=15, show=False)
        plt.title(f"SHAP Waterfall — {model_name} — Sample #{sample_idx}",
                  fontsize=12, fontweight="bold")
        plt.tight_layout()

        if save:
            path = os.path.join(self.figures_path,
                                f"shap_waterfall_{model_name}_{sample_idx}.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            logger.info("Saved → %s", path)
        plt.close()

    def plot_dependence(
        self,
        model_name: str,
        X: np.ndarray,
        feature_names: List[str],
        feature: str,
        interaction_feature: str = "auto",
        save: bool = True,
    ) -> plt.Figure:
        """
        SHAP dependence plot — how SHAP value for `feature` varies
        with its raw value, colour-coded by an interaction feature.
        """
        shap_vals = self._shap_values.get(model_name)
        if shap_vals is None:
            raise RuntimeError("Call compute_shap_values() first.")

        sample_size = self.xc["shap_sample_size"]
        idx = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
        X_sample = X[idx]

        feat_idx = feature_names.index(feature)

        fig = plt.figure(figsize=(8, 5))
        shap.dependence_plot(
            feat_idx, shap_vals, X_sample,
            feature_names=feature_names,
            interaction_index=interaction_feature,
            show=False,
        )
        plt.title(f"SHAP Dependence — {feature} ({model_name})",
                  fontsize=12, fontweight="bold")
        plt.tight_layout()

        if save:
            path = os.path.join(
                self.figures_path, f"shap_dependence_{model_name}_{feature}.png"
            )
            fig.savefig(path, dpi=150)
        return fig

    # ------------------------------------------------------------------ #
    # Drift monitoring helper                                              #
    # ------------------------------------------------------------------ #

    def compute_feature_drift(
        self,
        X_train: np.ndarray,
        X_live: np.ndarray,
        feature_names: List[str],
        top_n: int = 10,
    ) -> pd.DataFrame:
        """
        Population Stability Index (PSI) per feature.
        PSI > 0.2 signals significant distribution shift → model retraining needed.
        """
        def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
            breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
            breakpoints = np.unique(breakpoints)
            exp_pct = np.histogram(expected, breakpoints)[0] / len(expected) + 1e-6
            act_pct = np.histogram(actual,   breakpoints)[0] / len(actual)   + 1e-6
            exp_pct /= exp_pct.sum()
            act_pct /= act_pct.sum()
            return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

        records = []
        for i, feat in enumerate(feature_names):
            psi = _psi(X_train[:, i], X_live[:, i])
            flag = "🔴 RETRAIN" if psi > 0.2 else ("🟡 MONITOR" if psi > 0.1 else "🟢 OK")
            records.append({"feature": feat, "PSI": round(psi, 4), "status": flag})

        df = pd.DataFrame(records).sort_values("PSI", ascending=False)
        logger.info("Top drifting features:\n%s", df.head(top_n).to_string(index=False))
        return df
