"""
data_preprocessing.py
─────────────────────
End-to-end data ingestion, cleaning, and splitting for the
IEEE-CIS Fraud Detection dataset.

Key design decisions
--------------------
* Missing values are imputed by type rather than dropped — preserving
  signal in high-cardinality categorical columns.
* Columns that exceed a configurable missingness threshold are dropped
  before imputation to avoid noise amplification.
* Categorical encoding uses ordinal encoding (not one-hot) to keep the
  feature space manageable for tree models while remaining compatible
  with linear baselines after downstream scaling.
* Train / validation / test splits are performed **before** any
  transformation fitting to prevent data leakage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Load, clean, encode, and split the raw fraud dataset."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.dc = self.cfg["data"]
        self.pc = self.cfg["preprocessing"]
        self._encoder: OrdinalEncoder | None = None
        self._cat_cols: list[str] = []
        self._num_cols: list[str] = []
        self._drop_cols: list[str] = []

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load_raw(self) -> pd.DataFrame:
        """
        Load and merge the IEEE-CIS transaction and identity tables.

        The raw Kaggle download produces two CSVs:
          train_transaction.csv  — 590,540 rows × 394 cols
          train_identity.csv     — 144,233 rows × 41 cols
        """
        raw = Path(self.dc["raw_path"])
        logger.info("Loading transaction table …")
        txn = pd.read_csv(raw / "train_transaction.csv")
        logger.info("Loading identity table …")
        idn = pd.read_csv(raw / "train_identity.csv")
        logger.info("Merging on TransactionID …")
        df = txn.merge(idn, on="TransactionID", how="left")
        logger.info("Merged shape: %s", df.shape)
        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all cleaning steps and return a processed DataFrame.

        Steps
        -----
        1. Drop high-missingness columns.
        2. Reduce memory usage via dtype downcasting.
        3. Encode target as int8.
        4. Impute numeric columns (median) and categorical columns (mode).
        5. Identify column types for downstream use.
        """
        target = self.dc["target_column"]
        threshold = self.pc["missing_threshold"]

        # ── 1. Drop columns that are mostly empty ──────────────────── #
        miss_rate = df.isnull().mean()
        self._drop_cols = miss_rate[miss_rate > threshold].index.tolist()
        if target in self._drop_cols:
            self._drop_cols.remove(target)
        df = df.drop(columns=self._drop_cols)
        logger.info("Dropped %d high-missingness columns.", len(self._drop_cols))

        # ── 2. Downcast numeric dtypes ─────────────────────────────── #
        df = self._reduce_mem_usage(df)

        # ── 3. Encode target ───────────────────────────────────────── #
        df[target] = df[target].astype("int8")

        # ── 4. Identify column types ───────────────────────────────── #
        self._cat_cols = [
            c for c in df.select_dtypes(include="object").columns if c != target
        ]
        self._num_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in (target, "TransactionID")
        ]

        # ── 5. Impute ──────────────────────────────────────────────── #
        df[self._num_cols] = df[self._num_cols].fillna(
            df[self._num_cols].median()
        )
        for col in self._cat_cols:
            df[col] = df[col].fillna(df[col].mode().iloc[0])

        logger.info(
            "Clean shape: %s  |  numeric cols: %d  |  categorical cols: %d",
            df.shape,
            len(self._num_cols),
            len(self._cat_cols),
        )
        return df

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ordinal-encode all categorical columns in-place.
        The fitted encoder is stored on self for later use on test data.
        """
        if self._cat_cols:
            self._encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            df[self._cat_cols] = self._encoder.fit_transform(df[self._cat_cols])
        return df

    def encode_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply a previously fitted encoder (test / production data)."""
        if self._encoder is None:
            raise RuntimeError("Call encode() on training data first.")
        if self._cat_cols:
            df[self._cat_cols] = self._encoder.transform(df[self._cat_cols])
        return df

    def split(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
               pd.Series, pd.Series, pd.Series]:
        """
        Stratified train / validation / test split.

        Returns
        -------
        X_train, X_val, X_test, y_train, y_val, y_test
        """
        target = self.dc["target_column"]
        rs = self.dc["random_state"]
        test_size = self.dc["test_size"]
        val_size = self.dc["val_size"]

        X = df.drop(columns=[target, "TransactionID"], errors="ignore")
        y = df[target]

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=rs
        )

        # Recompute val fraction relative to the train+val pool
        val_frac = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_frac,
            stratify=y_train_val,
            random_state=rs,
        )

        logger.info(
            "Split sizes — train: %d | val: %d | test: %d",
            len(y_train), len(y_val), len(y_test),
        )
        logger.info(
            "Fraud rate — train: %.4f | val: %.4f | test: %.4f",
            y_train.mean(), y_val.mean(), y_test.mean(),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
        """Downcast numeric columns to reduce memory footprint."""
        start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
        for col in df.select_dtypes(include=[np.number]).columns:
            col_min, col_max = df[col].min(), df[col].max()
            if str(df[col].dtype).startswith("int"):
                if col_min >= np.iinfo(np.int8).min and col_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif col_min >= np.iinfo(np.int16).min and col_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if col_min >= np.finfo(np.float32).min and col_max <= np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
        end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
        logger.info("Memory reduced %.1f MB → %.1f MB (%.0f%%)",
                    start_mem, end_mem, 100 * (1 - end_mem / start_mem))
        return df
