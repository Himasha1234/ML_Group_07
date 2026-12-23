from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def _find_smart_6hour_files(root: Path):
    # Recursively locate all smart 6-hour meter CSV files regardless of subfolder depth.
    matches = []
    for p in sorted(root.rglob("*.csv")):
        name_low = p.name.lower()
        if name_low.startswith("smart_6hour_") and name_low.endswith(".csv"):
            matches.append(p)
    return matches


def _find_monthly_file(root: Path):
    # Locate the non-smart monthly consumption CSV file.
    for p in sorted(root.rglob("*.csv")):
        if p.name.lower() == "monthly_consumption.csv":
            return p
    return None


def load_and_build_shared_splits(
    data_dir: str = ".",
    n_households: int = 250,
    spike_quantile: float = 0.90,
    max_smart_interval_kwh: float = 500.0,
    random_state: int = 42,
):
    base_path = Path(data_dir)

    smart_paths = _find_smart_6hour_files(base_path)
    if not smart_paths:
        raise FileNotFoundError(f"No smart_6hour_*.csv files found under '{data_dir}'")

    keep_smart_cols = [
        "household_ID",
        "DATE",
        "TIME",
        "SUB_TYPE",
        "TOTAL_IMPORT (kWh)",
    ]
    smart_dfs = []
    for p in smart_paths:
        temp = pd.read_csv(
            p,
            usecols=lambda c: c in keep_smart_cols,
            low_memory=False,
        )
        temp["household_ID"] = temp["household_ID"].astype(str).str.strip()
        dt_str = (
            temp["DATE"].astype(str).str.strip()
            + " "
            + temp["TIME"].astype(str).str.strip()
        )
        temp["timestamp"] = pd.to_datetime(dt_str, errors="coerce")
        temp["raw_val"] = pd.to_numeric(temp["TOTAL_IMPORT (kWh)"], errors="coerce")
        temp["meter_type"] = (
            temp["SUB_TYPE"].astype(str).str.strip().replace({"nan": "Smart_6Hr"})
        )
        temp["is_smart"] = 1
        temp = temp.dropna(subset=["household_ID", "timestamp", "raw_val"])
        smart_dfs.append(
            temp[["household_ID", "timestamp", "meter_type", "is_smart", "raw_val"]]
        )

    df_smart = pd.concat(smart_dfs, ignore_index=True)
    df_smart = df_smart.sort_values(["household_ID", "timestamp"]).reset_index(drop=True)
    df_smart = df_smart.drop_duplicates(subset=["household_ID", "timestamp"], keep="last")

    # Smart meter readings are cumulative imports; diff() converts them to interval usage.
    df_smart["consumption_kwh"] = df_smart.groupby("household_ID")["raw_val"].diff()
    df_smart = df_smart.dropna(subset=["consumption_kwh"])
    # Filter negative resets and extreme meter-rollover spikes.
    df_smart = df_smart[
        (df_smart["consumption_kwh"] >= 0)
        & (df_smart["consumption_kwh"] <= max_smart_interval_kwh)
    ].copy()

    monthly_path = _find_monthly_file(base_path)
    if monthly_path is None:
        raise FileNotFoundError(f"monthly_consumption.csv not found under '{data_dir}'")

    df_monthly = pd.read_csv(monthly_path, low_memory=False)
    df_monthly["household_ID"] = df_monthly["household_ID"].astype(str).str.strip()
    df_monthly["timestamp"] = pd.to_datetime(
        df_monthly["month"].astype(str).str.strip(), errors="coerce"
    )
    df_monthly["consumption_kwh"] = pd.to_numeric(
        df_monthly["consumption"], errors="coerce"
    )
    df_monthly["meter_type"] = "NonSmart_Monthly"
    df_monthly["is_smart"] = 0
    df_monthly = df_monthly.dropna(
        subset=["household_ID", "timestamp", "consumption_kwh"]
    )
    df_monthly = df_monthly[df_monthly["consumption_kwh"] >= 0].copy()
    df_monthly = df_monthly.drop_duplicates(
        subset=["household_ID", "timestamp"], keep="last"
    )
    df_monthly = df_monthly.sort_values(["household_ID", "timestamp"]).reset_index(
        drop=True
    )

    common_cols = [
        "household_ID",
        "timestamp",
        "meter_type",
        "is_smart",
        "consumption_kwh",
    ]
    df_all = pd.concat(
        [df_smart[common_cols], df_monthly[common_cols]], ignore_index=True
    )
    # Keep households with enough history for lag/rolling features.
    hh_counts = df_all["household_ID"].value_counts()
    valid_hhs = hh_counts[hh_counts >= 5].index
    df_all = df_all[df_all["household_ID"].isin(valid_hhs)].copy()

    selected_hhs = sorted(df_all["household_ID"].unique())[:n_households]
    df_sub = df_all[df_all["household_ID"].isin(selected_hhs)].copy()
    df_sub = df_sub.sort_values(["household_ID", "timestamp"]).reset_index(drop=True)

    # Compute spike threshold per meter_type so smart and monthly meters stay comparable.
    p90_per_meter = df_sub.groupby("meter_type")["consumption_kwh"].quantile(
        spike_quantile
    )
    df_sub["p90_threshold"] = df_sub["meter_type"].map(p90_per_meter)
    df_sub["spike_target"] = (
        df_sub["consumption_kwh"] > df_sub["p90_threshold"]
    ).astype(int)

    # Calendar features derived strictly from the row's own timestamp.
    df_sub["hour"] = df_sub["timestamp"].dt.hour
    df_sub["day_of_week"] = df_sub["timestamp"].dt.dayofweek
    df_sub["is_weekend"] = df_sub["day_of_week"].isin([5, 6]).astype(int)

    # Shift(1) ensures lags and rolling stats only use past observations (no leakage).
    g = df_sub.groupby("household_ID")["consumption_kwh"]
    df_sub["lag_1"] = g.shift(1)
    df_sub["lag_2"] = g.shift(2)
    df_sub["rolling_mean_3"] = (
        g.shift(1).rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    df_sub["rolling_std_3"] = (
        g.shift(1)
        .rolling(window=3, min_periods=1)
        .std()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )

    base_feature_cols = [
        "hour",
        "day_of_week",
        "is_weekend",
        "is_smart",
        "lag_1",
        "lag_2",
        "rolling_mean_3",
        "rolling_std_3",
    ]
    df_clean = df_sub.dropna(
        subset=base_feature_cols + ["spike_target", "household_ID"]
    ).reset_index(drop=True)

    # GroupShuffleSplit prevents the same household from appearing in both train and test.
    gss_test = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=random_state
    )
    trainval_idx, test_idx = next(
        gss_test.split(
            df_clean, df_clean["spike_target"], groups=df_clean["household_ID"]
        )
    )
    df_trainval = df_clean.iloc[trainval_idx].reset_index(drop=True)
    df_test = df_clean.iloc[test_idx].reset_index(drop=True)

    # Second group split carves out validation from trainval (~70/15/15 overall).
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=0.1765, random_state=random_state
    )
    train_idx, val_idx = next(
        gss_val.split(
            df_trainval,
            df_trainval["spike_target"],
            groups=df_trainval["household_ID"],
        )
    )
    df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
    df_val = df_trainval.iloc[val_idx].reset_index(drop=True)

    return df_train, df_val, df_test, base_feature_cols