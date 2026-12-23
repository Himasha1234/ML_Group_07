from pathlib import Path
import numpy as np
import pandas as pd


def _find_survey_csv(root: Path, filename: str):
    # Case-insensitive recursive lookup so subfolder layouts don't break loading.
    target = filename.lower()
    for p in sorted(root.rglob("*.csv")):
        if p.name.lower() == target:
            return p
    return None


def _to_yes_flag(series: pd.Series) -> pd.Series:
    # Normalize mixed boolean/numeric/text survey flags into binary 0/1.
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)
    s = series.astype(str).str.strip().str.lower()
    return s.isin(["yes", "true", "1", "1.0", "y"]).astype(int)


def _to_ordinal_behaviour(series: pd.Series) -> pd.Series:
    """Maps common text/ordinal survey answers to clean numeric scores (0..3)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0)
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "never": 0.0,
        "rarely": 1.0,
        "sometimes": 2.0,
        "often": 3.0,
        "always": 3.0,
        "no": 0.0,
        "yes": 1.0,
    }
    mapped = s.map(mapping)
    if mapped.notna().mean() >= 0.3:
        return mapped.fillna(0.0)
    # Fallback: extract leading integer if present (e.g. "2 - Sometimes").
    extracted = pd.to_numeric(s.str.extract(r"(\d+)")[0], errors="coerce")
    return extracted.fillna(0.0)


def build_household_survey_features(data_dir: str = ".") -> pd.DataFrame:
    # Aggregate household-level survey tables so left-joining never duplicates rows.
    base = Path(data_dir)
    frames = []

    # 1. AC Roster: weekly runtime + inverter flag.
    for ac_name in ["w2_ac_roster.csv", "w3_ac_roster.csv", "w1_ac_roster.csv"]:
        p = _find_survey_csv(base, ac_name)
        if p is not None:
            ac = pd.read_csv(p, low_memory=False)
            ac["household_ID"] = ac["household_ID"].astype(str).str.strip()
            day_col = next(
                (c for c in ac.columns if "daytime" in c.lower() and "hour" in c.lower()),
                None,
            )
            night_col = next(
                (c for c in ac.columns if "night" in c.lower() and "hour" in c.lower()),
                None,
            )
            inv_col = next(
                (
                    c
                    for c in ac.columns
                    if "inverter" in c.lower() or "invertor" in c.lower()
                ),
                None,
            )
            # Clip hours to [0, 168] to guard against survey entry typos.
            ac["ac_day_hrs"] = (
                pd.to_numeric(ac[day_col], errors="coerce")
                .clip(lower=0, upper=168)
                .fillna(0)
                if day_col
                else 0.0
            )
            ac["ac_night_hrs"] = (
                pd.to_numeric(ac[night_col], errors="coerce")
                .clip(lower=0, upper=168)
                .fillna(0)
                if night_col
                else 0.0
            )
            ac["ac_wk_hrs"] = ac["ac_day_hrs"] + ac["ac_night_hrs"]
            ac["ac_inv_flag"] = _to_yes_flag(ac[inv_col]) if inv_col else 0
            agg_ac = ac.groupby("household_ID", as_index=False).agg(
                ac_count=("household_ID", "size"),
                ac_total_weekly_hours=("ac_wk_hrs", "sum"),
                ac_any_inverter=("ac_inv_flag", "max"),
            )
            agg_ac["has_ac"] = (agg_ac["ac_count"] > 0).astype(int)
            frames.append(agg_ac)
            break

    # 2. Appliance Usage: count and total weekly hours.
    for app_name in [
        "w2_appliance_usage.csv",
        "w3_appliance_usage.csv",
        "w1_appliances.csv",
    ]:
        p = _find_survey_csv(base, app_name)
        if p is not None:
            app = pd.read_csv(p, low_memory=False)
            app["household_ID"] = app["household_ID"].astype(str).str.strip()
            hrs_col = next(
                (c for c in app.columns if "hour" in c.lower() and "used" in c.lower()),
                None,
            )
            app["app_wk_hrs"] = (
                pd.to_numeric(app[hrs_col], errors="coerce")
                .clip(lower=0, upper=168)
                .fillna(0)
                if hrs_col
                else 0.0
            )
            agg_app = app.groupby("household_ID", as_index=False).agg(
                appliance_count=("household_ID", "size"),
                appliance_total_weekly_hours=("app_wk_hrs", "sum"),
            )
            frames.append(agg_app)
            break

    # 3. Electricity Generation / Cooking / Backup (Wave 1).
    eg_path = _find_survey_csv(
        base, "w1_electricity_generation_water_heating_cooking.csv"
    )
    if eg_path is not None:
        eg = pd.read_csv(eg_path, low_memory=False)
        eg["household_ID"] = eg["household_ID"].astype(str).str.strip()
        out_eg = pd.DataFrame({"household_ID": eg["household_ID"]})
        if "generate_electicity_using_solar_energy" in eg.columns:
            out_eg["has_solar"] = _to_yes_flag(
                eg["generate_electicity_using_solar_energy"]
            )
        if "electricity_from_national_grid_used_for_cooking" in eg.columns:
            out_eg["uses_grid_cooking"] = _to_yes_flag(
                eg["electricity_from_national_grid_used_for_cooking"]
            )
        if "have_backup_generator" in eg.columns:
            out_eg["has_backup_generator"] = _to_yes_flag(eg["have_backup_generator"])
        out_eg = out_eg.groupby("household_ID", as_index=False).max()
        frames.append(out_eg)

    # 4. Fan Roster: total & night-time share.
    for fan_name in ["w2_fan_roster.csv", "w3_fan_roster.csv", "w1_fan_roster.csv"]:
        p = _find_survey_csv(base, fan_name)
        if p is not None:
            fan = pd.read_csv(p, low_memory=False)
            fan["household_ID"] = fan["household_ID"].astype(str).str.strip()
            day_col = next(
                (c for c in fan.columns if "daytime" in c.lower() and "hour" in c.lower()),
                None,
            )
            night_col = next(
                (c for c in fan.columns if "night" in c.lower() and "hour" in c.lower()),
                None,
            )
            fan["fan_day_hrs"] = (
                pd.to_numeric(fan[day_col], errors="coerce")
                .clip(lower=0, upper=168)
                .fillna(0)
                if day_col
                else 0.0
            )
            fan["fan_night_hrs"] = (
                pd.to_numeric(fan[night_col], errors="coerce")
                .clip(lower=0, upper=168)
                .fillna(0)
                if night_col
                else 0.0
            )
            fan["fan_wk_hrs"] = fan["fan_day_hrs"] + fan["fan_night_hrs"]
            agg_fan = fan.groupby("household_ID", as_index=False).agg(
                fan_count=("household_ID", "size"),
                fan_total_weekly_hours=("fan_wk_hrs", "sum"),
                fan_night_hours=("fan_night_hrs", "sum"),
            )
            agg_fan["fan_night_ratio"] = np.where(
                agg_fan["fan_total_weekly_hours"] > 0,
                agg_fan["fan_night_hours"] / agg_fan["fan_total_weekly_hours"],
                0.0,
            )
            frames.append(agg_fan)
            break

    # 5. Wave 2 Behaviour composite score.
    w2_beh_path = _find_survey_csv(base, "w2_behaviour.csv")
    if w2_beh_path is not None:
        beh2 = pd.read_csv(w2_beh_path, low_memory=False)
        beh2["household_ID"] = beh2["household_ID"].astype(str).str.strip()
        beh_cols = [c for c in beh2.columns if c != "household_ID"]
        out_b2 = pd.DataFrame({"household_ID": beh2["household_ID"]})
        for c in beh_cols:
            out_b2[c] = _to_ordinal_behaviour(beh2[c])
        out_b2["w2_behaviour_score"] = out_b2[beh_cols].mean(axis=1)
        out_b2 = (
            out_b2[["household_ID", "w2_behaviour_score"]]
            .groupby("household_ID", as_index=False)
            .mean()
        )
        frames.append(out_b2)

    # 6. Wave 3 Behaviour reduction indicators.
    w3_beh_path = _find_survey_csv(base, "w3_behaviour_data.csv")
    if w3_beh_path is not None:
        beh3 = pd.read_csv(w3_beh_path, low_memory=False)
        beh3["household_ID"] = beh3["household_ID"].astype(str).str.strip()
        out_b3 = pd.DataFrame({"household_ID": beh3["household_ID"]})

        if "consciously_reduced" in beh3.columns:
            out_b3["consciously_reduced"] = _to_yes_flag(beh3["consciously_reduced"])

        reduced_app_cols = [
            c for c in beh3.columns if c.startswith("consciously_reduced_appliance")
        ]
        if reduced_app_cols:
            reduced_flags = pd.DataFrame(
                {c: _to_yes_flag(beh3[c]) for c in reduced_app_cols}
            )
            out_b3["num_consciously_reduced_appliances"] = reduced_flags.sum(axis=1)

        if "switching_off_refrigerator" in beh3.columns:
            out_b3["switching_off_refrigerator"] = _to_yes_flag(
                beh3["switching_off_refrigerator"]
            )
        if "buying_before_unusable" in beh3.columns:
            out_b3["buying_before_unusable"] = _to_yes_flag(
                beh3["buying_before_unusable"]
            )

        out_b3 = out_b3.groupby("household_ID", as_index=False).max()
        frames.append(out_b3)

    if not frames:
        return pd.DataFrame(columns=["household_ID"])

    # Outer merge keeps households that only appear in a subset of survey waves.
    survey_df = frames[0]
    for nxt in frames[1:]:
        survey_df = survey_df.merge(nxt, on="household_ID", how="outer")

    num_cols = [c for c in survey_df.columns if c != "household_ID"]
    survey_df[num_cols] = survey_df[num_cols].fillna(0)
    return survey_df


def attach_survey_features(
    df_split: pd.DataFrame, survey_df: pd.DataFrame, base_feature_cols: list
):
    if survey_df.empty:
        return df_split.copy(), list(base_feature_cols)

    out = df_split.copy()
    out["household_ID"] = out["household_ID"].astype(str).str.strip()
    out = out.merge(survey_df, on="household_ID", how="left")

    added_cols = [c for c in survey_df.columns if c != "household_ID"]
    for c in added_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0)

    # Preserve order and prevent duplicate feature names.
    updated_features = list(dict.fromkeys(base_feature_cols + added_cols))
    return out, updated_features


def build_monthly_consumption_baseline(
    data_dir: str = ".", allowed_household_ids=None
) -> pd.DataFrame:
    """Computes per-household monthly summary stats (optionally restricted to train IDs)."""
    p = _find_survey_csv(Path(data_dir), "monthly_consumption.csv")
    if p is None:
        return pd.DataFrame(columns=["household_ID"])

    mc = pd.read_csv(p, low_memory=False)
    mc["household_ID"] = mc["household_ID"].astype(str).str.strip()
    # Restricting to train household IDs avoids val/test baseline leakage.
    if allowed_household_ids is not None:
        allowed = {str(h).strip() for h in allowed_household_ids}
        mc = mc[mc["household_ID"].isin(allowed)]

    mc["consumption"] = pd.to_numeric(mc["consumption"], errors="coerce")
    mc = mc.dropna(subset=["consumption"])
    if mc.empty:
        return pd.DataFrame(columns=["household_ID"])

    agg = mc.groupby("household_ID", as_index=False).agg(
        monthly_consumption_mean=("consumption", "mean"),
        monthly_consumption_max=("consumption", "max"),
        monthly_consumption_std=("consumption", "std"),
    )
    agg["monthly_consumption_std"] = agg["monthly_consumption_std"].fillna(0.0)
    agg["monthly_consumption_range"] = (
        agg["monthly_consumption_max"] - agg["monthly_consumption_mean"]
    )
    return agg


def attach_monthly_consumption_features(
    df_split: pd.DataFrame, monthly_df: pd.DataFrame, feature_cols: list
):
    if monthly_df.empty:
        return df_split.copy(), list(feature_cols)

    out = df_split.copy()
    out["household_ID"] = out["household_ID"].astype(str).str.strip()
    out = out.merge(monthly_df, on="household_ID", how="left")

    added_cols = [c for c in monthly_df.columns if c != "household_ID"]
    global_means = monthly_df[added_cols].median()
    for c in added_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(float(global_means[c]))

    updated_features = list(dict.fromkeys(feature_cols + added_cols))
    return out, updated_features