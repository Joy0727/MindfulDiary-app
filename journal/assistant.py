from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, List, Optional

import pandas as pd

from analytics import PeriodType, compute_daily_trend, compute_period_summary

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore

if TYPE_CHECKING:  # pragma: no cover
    from emotion_model import EmotionAnalyzer
    from storage import JournalStorage


class ReflectiveAssistant:
    def __init__(
        self,
        storage: "JournalStorage",
        analyzer: "EmotionAnalyzer",
        model_name: Optional[str] = None,
    ) -> None:
        self.storage = storage
        self.analyzer = analyzer

        # ---------------------------------------
        # 🔥 Insert your OpenAI API key here
        # ---------------------------------------
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key)

        # Default model (you can change it)
        self.model_name = model_name or "gpt-4o-mini"

        # Initialize OpenAI client
        if OpenAI:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None

    def answer(self, question: str) -> str:
        df = self.storage.load_entries()
        if df.empty:
            return (
                "I don't see any journal entries yet. Please write a few reflections "
                "so I can analyze your emotional patterns."
            )

        context = self._build_context(df)
        prompt = self._build_prompt(question, context)

        # --------------------------
        # Call OpenAI API
        # --------------------------
        if self.client:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a supportive therapist."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                )
                content = response.choices[0].message.content
                if content:
                    return content.strip()
            except Exception as exc:  # pragma: no cover
                return (
                    "I had trouble connecting to the AI service.\n\n"
                    "Here is a quick summary based on your stored data:\n\n"
                    f"{self._local_response(question, context)}\n\n"
                    f"(error: {exc})"
                )

        # Fallback local summary (no API access)
        return self._local_response(question, context)

    def _build_context(self, df: pd.DataFrame) -> Dict[str, object]:
        recent = df.sort_values("date", ascending=False).head(10)
        trend = compute_daily_trend(df).tail(10)
        weekly = compute_period_summary(df, PeriodType.WEEK)
        quarterly = compute_period_summary(df, PeriodType.QUARTER)

        recent_entries: List[str] = []
        for _, row in recent.iterrows():
            keywords = ", ".join(row["keywords"]) if row["keywords"] else "none"
            recent_entries.append(
                f"{row['date']}: {row['primary_emotion']} (intensity {row['intensity']:.2f}) | keywords: {keywords}"
            )

        return {
            "recent_entries": recent_entries,
            "trend": trend.to_dict(orient="records"),
            "weekly": weekly,
            "quarterly": quarterly,
        }

    def _build_prompt(self, question: str, context: Dict[str, object]) -> str:
        entries = "\n".join(context["recent_entries"])
        trend_lines = "\n".join(
            f"{item['date']}: {item['primary_emotion']} ({item['intensity']:.2f})"
            for item in context["trend"]
        )

        weekly = context["weekly"]
        quarterly = context["quarterly"]

        return (
            "You are a mindful, psychologically informed assistant. "
            "Ground every insight strictly in the user's stored emotional data.\n\n"
            f"Recent entries:\n{entries}\n\n"
            f"Trend snapshot:\n{trend_lines}\n\n"
            f"Weekly summary: {weekly}\n"
            f"Quarterly summary: {quarterly}\n\n"
            f"User question: {question}"
        )

    def _local_response(self, question: str, context: Dict[str, object]) -> str:
        weekly = context["weekly"]
        quarterly = context["quarterly"]
        recent = context["recent_entries"]
        latest = recent[0] if recent else "No recent entries available."

        return (
            "Here is a quick reflection using your stored emotional data:\n"
            f"- Most recent entry: {latest}\n"
            f"- Weekly summary: {weekly}\n"
            f"- Quarterly summary: {quarterly}\n\n"
            f"Think about how these emotional patterns relate to your question: "
            f"“{question}”. Consider recurring triggers, changes in intensity, and "
            "whether certain emotions are stabilizing or fluctuating."
        )


















