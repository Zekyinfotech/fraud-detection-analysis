"""
models.py
─────────
Model suite for fraud detection:

  1. LogisticRegression  — interpretable baseline with class weighting
  2. XGBoost             — gradient-boosted trees, primary supervised model
  3. LightGBM            — faster gradient boosting, secondary supervised model
  4. IsolationForest     — unsupervised anomaly detection (no label required)

Design decisions
----------------
* SMOTE is applied only to training data, fitted before model training.
* XGBoost and LightGBM use early stopping on the validation set to
  prevent overfitting without a separate hyperparameter sweep.
* IsolationForest uses predicted anomaly scores as a soft ranking,
  enabling threshold tuning just like a probabilistic classifier.
* All supervised models expose `predict_proba` so the Evaluator can
  tune the operating threshold independently of training.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


class FraudDetectionModels:
    """Train and persist the full model suite."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.mc = self.cfg["models"]
        self.ic = self.cfg["imbalance"]
        self.rs = self.cfg["data"]["random_state"]
        self.models: Dict[str, object] = {}
        self._scaler: Optional[StandardScaler] = None

    # ------------------------------------------------------------------ #
    # Imbalance handling                                                   #
    # ------------------------------------------------------------------ #

    def resample(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample the training set to address class imbalance.

        strategy options
        ----------------
        smote        : Synthetic Minority Over-sampling
        adasyn       : Adaptive Synthetic Sampling
        class_weight : No resampling — handled in model params
        combined     : SMOTETomek (over + under combined)
        """
        strategy = self.ic.get("strategy", "combined")
        ratio = self.ic.get("sampling_ratio", 0.1)
        logger.info("Resampling strategy: %s", strategy)

        if strategy == "smote":
            sampler = SMOTE(sampling_strategy=ratio, random_state=self.rs)
        elif strategy == "adasyn":
            sampler = ADASYN(sampling_strategy=ratio, random_state=self.rs)
        elif strategy == "combined":
            sampler = SMOTETomek(
                smote=SMOTE(sampling_strategy=ratio, random_state=self.rs),
                random_state=self.rs,
            )
        else:
            logger.info("class_weight strategy — skipping resampling.")
            return X.values, y.values

        X_res, y_res = sampler.fit_resample(X, y)
        logger.info(
            "After resampling — fraud: %d (%.2f%%)",
            y_res.sum(), 100 * y_res.mean(),
        )
        return X_res, y_res

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #

    def train_logistic_regression(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> LogisticRegression:
        """
        Logistic Regression baseline.
        Requires feature scaling — fitted here and stored for later use.
        """
        cfg = self.mc["logistic_regression"]
        logger.info("Training Logistic Regression …")

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_train)

        model = LogisticRegression(
            C=cfg["C"],
            max_iter=cfg["max_iter"],
            class_weight=cfg["class_weight"],
            solver=cfg["solver"],
            random_state=self.rs,
            n_jobs=-1,
        )
        model.fit(X_scaled, y_train)
        self.models["logistic_regression"] = model
        logger.info("Logistic Regression — done.")
        return model

    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> XGBClassifier:
        """XGBoost with early stopping on validation PR-AUC."""
        cfg = self.mc["xgboost"]
        logger.info("Training XGBoost …")

        model = XGBClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            scale_pos_weight=cfg["scale_pos_weight"],
            eval_metric=cfg["eval_metric"],
            early_stopping_rounds=cfg["early_stopping_rounds"],
            random_state=self.rs,
            tree_method="hist",
            n_jobs=-1,
            use_label_encoder=False,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=100,
        )
        self.models["xgboost"] = model
        logger.info(
            "XGBoost — best iteration: %d", model.best_iteration
        )
        return model

    def train_lightgbm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Optional[list] = None,
    ) -> LGBMClassifier:
        """LightGBM with early stopping."""
        cfg = self.mc["lightgbm"]
        logger.info("Training LightGBM …")

        model = LGBMClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            num_leaves=cfg["num_leaves"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            is_unbalance=cfg["is_unbalance"],
            metric=cfg["metric"],
            early_stopping_round=cfg["early_stopping_round"],
            random_state=self.rs,
            n_jobs=-1,
            verbose=-1,
        )
        callbacks = []
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            feature_name=feature_names or "auto",
            callbacks=callbacks,
        )
        self.models["lightgbm"] = model
        logger.info(
            "LightGBM — best iteration: %d", model.best_iteration_
        )
        return model

    def train_isolation_forest(
        self, X_train: np.ndarray
    ) -> IsolationForest:
        """
        Unsupervised anomaly detection — no labels used.
        Returns anomaly scores (lower = more anomalous).
        """
        cfg = self.mc["isolation_forest"]
        logger.info("Training Isolation Forest (unsupervised) …")

        model = IsolationForest(
            n_estimators=cfg["n_estimators"],
            contamination=cfg["contamination"],
            random_state=cfg["random_state"],
            n_jobs=-1,
        )
        model.fit(X_train)
        self.models["isolation_forest"] = model
        logger.info("Isolation Forest — done.")
        return model

    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> None:
        """
        Full training pipeline:
          1. Resample training data
          2. Train all four models
        """
        X_res, y_res = self.resample(X_train, y_train)
        X_val_arr = X_val.values
        y_val_arr = y_val.values

        self.train_logistic_regression(X_res, y_res)
        self.train_xgboost(X_res, y_res, X_val_arr, y_val_arr)
        self.train_lightgbm(
            X_res, y_res, X_val_arr, y_val_arr,
            feature_names=list(X_train.columns),
        )
        self.train_isolation_forest(X_res)
        logger.info("All models trained.")

    # ------------------------------------------------------------------ #
    # Inference                                                            #
    # ------------------------------------------------------------------ #

    def predict_proba(
        self, model_name: str, X: np.ndarray
    ) -> np.ndarray:
        """
        Return fraud probability scores for a given model.
        IsolationForest scores are inverted and normalised to [0, 1].
        """
        model = self.models[model_name]

        if model_name == "logistic_regression":
            if self._scaler is None:
                raise RuntimeError("Scaler not fitted.")
            X = self._scaler.transform(X)
            return model.predict_proba(X)[:, 1]

        if model_name == "isolation_forest":
            raw = model.decision_function(X)          # higher = more normal
            normed = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
            return 1.0 - normed                        # invert: higher = more fraud

        return model.predict_proba(X)[:, 1]

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, directory: str = "models/") -> None:
        """Persist all trained models and the scaler to disk."""
        os.makedirs(directory, exist_ok=True)
        for name, model in self.models.items():
            path = os.path.join(directory, f"{name}.joblib")
            joblib.dump(model, path)
            logger.info("Saved %s → %s", name, path)
        if self._scaler:
            joblib.dump(self._scaler, os.path.join(directory, "scaler.joblib"))

    def load(self, directory: str = "models/") -> None:
        """Load previously saved models from disk."""
        for name in ["logistic_regression", "xgboost", "lightgbm", "isolation_forest"]:
            path = os.path.join(directory, f"{name}.joblib")
            if os.path.exists(path):
                self.models[name] = joblib.load(path)
                logger.info("Loaded %s ← %s", name, path)
        scaler_path = os.path.join(directory, "scaler.joblib")
        if os.path.exists(scaler_path):
            self._scaler = joblib.load(scaler_path)
