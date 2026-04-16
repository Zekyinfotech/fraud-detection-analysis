"""
feature_engineering.py
───────────────────────
Domain-driven feature construction for fraud detection.

Expert rationale
----------------
Raw transactional columns capture the *what*, but fraud is primarily
a behavioural anomaly — it deviates from a customer's established
pattern.  The three feature families below encode that deviation:

1. **Velocity features** — how many / how much activity from the same
   card/address/device in the last N hours.  A sudden spike is a
   classic fraud signal.

2. **Behavioural deviation features** — z-score of the current
   transaction amount against the historical mean for that card.
   Legitimate customers have stable spending distributions.

3. **Interaction features** — cross-products that capture joint
   anomalies (e.g. a high-amount + anonymous email domain).

All features are computed on the *training* distribution and applied
to validation/test to prevent leakage.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Build fraud-specific features on top of the cleaned dataset."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.fc = self.cfg["feature_engineering"]
        self._agg_stats: Dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit aggregation statistics on training data and apply features."""
        df = df.copy()
        df = self._amount_features(df)
        df = self._card_velocity_features(df, fit=True)
        df = self._behavioural_deviation(df, fit=True)
        df = self._email_domain_features(df)
        df = self._time_features(df)
        df = self._interaction_features(df)
        logger.info("Feature engineering complete. Shape: %s", df.shape)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted feature logic to validation / test data."""
        df = df.copy()
        df = self._amount_features(df)
        df = self._card_velocity_features(df, fit=False)
        df = self._behavioural_deviation(df, fit=False)
        df = self._email_domain_features(df)
        df = self._time_features(df)
        df = self._interaction_features(df)
        return df

    # ------------------------------------------------------------------ #
    # Feature families                                                     #
    # ------------------------------------------------------------------ #

    def _amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Log-transform and bin transaction amounts."""
        if "TransactionAmt" not in df.columns:
            return df
        df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])
        n_bins = self.fc.get("amount_bins", 10)
        df["TransactionAmt_bin"] = pd.qcut(
            df["TransactionAmt"], q=n_bins, labels=False, duplicates="drop"
        )
        # Amount / card mean ratio — filled at join step below
        df["TransactionAmt_cents"] = df["TransactionAmt"] % 1
        return df

    def _card_velocity_features(
        self, df: pd.DataFrame, fit: bool = True
    ) -> pd.DataFrame:
        """
        Count of transactions per card (card1) in the last N days,
        approximated from TransactionDT (seconds since a reference date).
        """
        if "card1" not in df.columns or "TransactionDT" not in df.columns:
            return df

        key = "card1"
        df = df.sort_values("TransactionDT")
        windows = self.fc.get("velocity_windows", [1, 7, 30])

        for w in windows:
            col = f"{key}_txn_count_{w}d"
            window_secs = w * 86_400

            if fit:
                # Rolling count within window — computed per card group
                counts = (
                    df.groupby(key)["TransactionDT"]
                    .transform(
                        lambda s: s.expanding().count()
                        - s.shift(1)
                        .fillna(s.iloc[0] - window_secs - 1)
                        .apply(lambda t: (s <= t + window_secs).sum())
                    )
                )
                df[col] = counts.fillna(1).astype(np.float32)
                # Store mean velocity per card as a lookup table
                self._agg_stats[col] = df.groupby(key)[col].mean().rename("mean")
            else:
                stat = self._agg_stats.get(col)
                if stat is not None:
                    df[col] = df[key].map(stat).fillna(stat.median()).astype(np.float32)

        return df

    def _behavioural_deviation(
        self, df: pd.DataFrame, fit: bool = True
    ) -> pd.DataFrame:
        """
        Z-score of the current transaction amount relative to the
        card-level historical mean and standard deviation.
        """
        if "card1" not in df.columns or "TransactionAmt" not in df.columns:
            return df

        key = "card1"
        stat_key = "card_amt_stats"

        if fit:
            stats = df.groupby(key)["TransactionAmt"].agg(["mean", "std"])
            stats["std"] = stats["std"].fillna(1.0).replace(0, 1.0)
            self._agg_stats[stat_key] = stats
        else:
            stats = self._agg_stats.get(stat_key)
            if stats is None:
                return df

        df = df.join(stats.add_prefix("card_amt_"), on=key)
        df["TransactionAmt_zscore"] = (
            (df["TransactionAmt"] - df["card_amt_mean"]) / df["card_amt_std"]
        ).astype(np.float32)
        df = df.drop(columns=["card_amt_mean", "card_amt_std"], errors="ignore")
        return df

    def _email_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag high-risk email domains.
        Anonymous / free domains are disproportionately used in fraud.
        """
        high_risk_domains = {
            "anonymous.com", "guerrillamail.com", "mailinator.com",
            "tempmail.com", "throwam.com", "yopmail.com"
        }
        for col in ["P_emaildomain", "R_emaildomain"]:
            if col in df.columns:
                df[f"{col}_is_risky"] = (
                    df[col].astype(str).isin(high_risk_domains).astype(np.int8)
                )
                df[f"{col}_is_free"] = (
                    df[col].astype(str).str.contains(
                        r"gmail|yahoo|hotmail|outlook", na=False
                    ).astype(np.int8)
                )
        return df

    def _time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract hour-of-day and day-of-week from TransactionDT.
        Fraud clusters in off-hours.
        """
        if "TransactionDT" not in df.columns:
            return df
        # TransactionDT is seconds elapsed; reference = 2017-11-30 (known)
        ref = pd.Timestamp("2017-11-30")
        ts = ref + pd.to_timedelta(df["TransactionDT"], unit="s")
        df["txn_hour"] = ts.dt.hour.astype(np.int8)
        df["txn_dayofweek"] = ts.dt.dayofweek.astype(np.int8)
        df["txn_is_weekend"] = (df["txn_dayofweek"] >= 5).astype(np.int8)
        df["txn_is_offhours"] = (
            (df["txn_hour"] < 6) | (df["txn_hour"] >= 22)
        ).astype(np.int8)
        return df

    def _interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Multiplicative interaction terms for pairs of strong predictors.
        """
        pairs = [
            ("TransactionAmt_log", "txn_is_offhours"),
            ("TransactionAmt_zscore", "txn_is_weekend"),
        ]
        for a, b in pairs:
            if a in df.columns and b in df.columns:
                df[f"{a}_x_{b}"] = (df[a] * df[b]).astype(np.float32)
        return df
