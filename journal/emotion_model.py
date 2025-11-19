from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TextClassificationPipeline,
)

logger = logging.getLogger("emotion_model")
logging.basicConfig(level=logging.INFO)


MODEL_NAME = "SamLowe/roberta-base-go_emotions"



@dataclass
class EmotionAnalyzer:
    """
    Production-ready emotion analyzer using the GoEmotions fine-tuned BERT model.
    """

    def __post_init__(self):
        logger.info(f"Loading emotion model: {MODEL_NAME}")

        self.device = "cpu"  # force CPU — avoids meta device issue

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float32,
            ).to(self.device)

            self.pipeline = TextClassificationPipeline(
                model=self.model,
                tokenizer=self.tokenizer,
                framework="pt",
                device=-1,    # CPU
                top_k=None,   # returns full score list
            )

            logger.info("Model loaded successfully")

        except Exception as ex:
            logger.error(f"Failed to load emotion model: {ex}")
            raise ex

    def analyze(self, text: str) -> Dict[str, List[str] | str | float]:
        try:
            outputs = self.pipeline(text)[0]  # list of {label, score}

            # Pick highest-score emotion
            best = max(outputs, key=lambda x: x["score"])
            primary = best["label"].lower()
            intensity = float(best["score"])  # 0–1 confidence

            # extract top 3 emotions as "keywords"
            top_keywords = sorted(outputs, key=lambda x: x["score"], reverse=True)
            keywords = [x["label"].lower() for x in top_keywords[:3]]

            return {
                "primary_emotion": primary,
                "intensity": round(float(intensity), 3),
                "keywords": keywords,
            }

        except Exception as ex:
            logger.warning(f"Error during emotion analysis: {ex}")
            return {
                "primary_emotion": "unknown",
                "intensity": 0.0,
                "keywords": [],
            }
