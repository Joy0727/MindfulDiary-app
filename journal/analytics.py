from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict

import numpy as np
import pandas as pd


class PeriodType(str, Enum):
    WEEK = "week"
    QUARTER = "quarter"


def _ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working["date"] = pd.to_datetime(working["date"])
    return working


def _mode(series: pd.Series) -> str:
    if series is None or series.empty:
        return "unknown"
    mode_values = series.mode()
    if mode_values.empty:
        return str(series.iloc[0])
    return str(mode_values.iloc[0])


def filter_by_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Filter dataframe to include only entries within the last N days."""
    if df.empty:
        return df
    
    working = _ensure_datetime(df)
    cutoff_date = (datetime.now() - timedelta(days=days)).date()
    mask = working["date"].dt.date >= cutoff_date
    return working.loc[mask].copy()


def compute_daily_trend(df: pd.DataFrame, include_overall: bool = True) -> pd.DataFrame:
    """
    Compute daily trend with per-emotion and overall mood trend.
    
    Args:
        df: DataFrame with journal entries
        include_overall: If True, includes an 'overall' emotion category with average intensity
        
    Returns:
        DataFrame with columns: date, intensity, primary_emotion
    """
    if df.empty:
        return pd.DataFrame(columns=["date", "intensity", "primary_emotion"])

    working = _ensure_datetime(df)
    
    # Compute per-emotion trends
    emotion_trends = []
    for emotion in working["primary_emotion"].unique():
        emotion_df = working[working["primary_emotion"] == emotion]
        grouped = (
            emotion_df.groupby("date")
            .agg(intensity=("intensity", "mean"))
            .reset_index()
        )
        grouped["primary_emotion"] = emotion
        emotion_trends.append(grouped)
    
    # Compute overall mood trend (average across all emotions per date)
    if include_overall:
        overall_trend = (
            working.groupby("date")
            .agg(intensity=("intensity", "mean"))
            .reset_index()
        )
        overall_trend["primary_emotion"] = "Overall Mood Trend"
        emotion_trends.append(overall_trend)
    
    # Combine all trends
    if emotion_trends:
        result = pd.concat(emotion_trends, ignore_index=True)
        result["intensity"] = result["intensity"].round(3)
        result = result.sort_values(["date", "primary_emotion"])
        return result
    
    return pd.DataFrame(columns=["date", "intensity", "primary_emotion"])


def compute_emotion_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the frequency distribution of primary emotions.
    
    Returns:
        DataFrame with columns: emotion, count, percentage
    """
    if df.empty:
        return pd.DataFrame(columns=["emotion", "count", "percentage"])
    
    working = _ensure_datetime(df)
    emotion_counts = working["primary_emotion"].value_counts().reset_index()
    emotion_counts.columns = ["emotion", "count"]
    total = emotion_counts["count"].sum()
    emotion_counts["percentage"] = (emotion_counts["count"] / total * 100).round(1)
    return emotion_counts


def compute_period_summary(df: pd.DataFrame, period: PeriodType) -> Dict[str, object]:
    """
    Dynamically compute period summary from the latest journal entries.
    This function is called fresh on each page render, ensuring summaries
    always reflect the most recent data.
    """
    if df.empty:
        return {"message": "No journal entries yet."}

    working = _ensure_datetime(df)
    today = datetime.now().date()
    if period == PeriodType.WEEK:
        start = today - timedelta(days=6)
        label = "last 7 days"
    else:
        start = today - timedelta(days=89)
        label = "last 90 days"

    mask = working["date"].dt.date.between(start, today)
    subset = working.loc[mask]
    if subset.empty:
        return {"message": f"No entries recorded in the {label}."}

    dominant_emotion = _mode(subset["primary_emotion"])
    mean_intensity = float(subset["intensity"].mean())
    intensity_std = float(subset["intensity"].std(ddof=0) or 0.0)
    stability = float(np.clip(1 - intensity_std, 0.0, 1.0))

    best_day_row = subset.loc[subset["intensity"].idxmax()]
    worst_day_row = subset.loc[subset["intensity"].idxmin()]

    keywords_series = subset["keywords"].explode()
    common_stressors = (
        keywords_series.value_counts().head(3).index.tolist()
        if keywords_series.notna().any()
        else []
    )

    return {
        "entries": int(len(subset)),
        "dominant_emotion": dominant_emotion,
        "average_intensity": round(mean_intensity, 3),
        "stability_score": round(stability, 3),
        "best_day": str(best_day_row["date"].date()),
        "best_day_emotion": best_day_row["primary_emotion"],
        "worst_day": str(worst_day_row["date"].date()),
        "worst_day_emotion": worst_day_row["primary_emotion"],
        "common_stressors": common_stressors,
    }





