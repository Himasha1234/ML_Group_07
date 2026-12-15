from pathlib import Path
import pandas as pd


def _find_survey_csv(root: Path, filename: str):
    target = filename.lower()
    for p in sorted(root.rglob("*.csv")):
        if p.name.lower() == target:
            return p
    return None


def _to_yes_flag(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)
    s = series.astype(str).str.strip().str.lower()
    return s.isin(["yes", "true", "1", "1.0"]).astype(int)


def build_household_survey_features(data_dir: str = ".") -> pd.DataFrame:
    base = Path(data_dir)
    frames = []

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

    if not frames:
        return pd.DataFrame(columns=["household_ID"])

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

    updated_features = list(dict.fromkeys(base_feature_cols + added_cols))
    return out, updated_features
