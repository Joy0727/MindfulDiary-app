from __future__ import annotations

import os
from datetime import date
from typing import Iterable, List, Optional

import pandas as pd

KEYWORDS_DELIMITER = "|"


def serialize_keywords(keywords: Iterable[str]) -> str:
    cleaned = [k.strip() for k in keywords if k.strip()]
    return KEYWORDS_DELIMITER.join(cleaned)


def deserialize_keywords(raw: str) -> List[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [token.strip() for token in raw.split(KEYWORDS_DELIMITER) if token.strip()]


class JournalStorage:
    def __init__(self, username: Optional[str] = None, data_path: Optional[str] = None):
        """
        Initialize journal storage for a specific user.
        
        Args:
            username: Username for user-specific storage. If provided, uses data/<username>/journal.csv
            data_path: Optional custom path. If username is provided, this is ignored.
        """
        if username:
            # User-specific storage
            user_data_dir = os.path.join("data", username)
            os.makedirs(user_data_dir, exist_ok=True)
            self.data_path = os.path.join(user_data_dir, "journal.csv")
            self.images_dir = os.path.join(user_data_dir, "images")
        else:
            # Default/legacy storage
            self.data_path = data_path or "data/journal.csv"
            data_dir = os.path.dirname(os.path.abspath(self.data_path))
            os.makedirs(data_dir, exist_ok=True)
            self.images_dir = os.path.join(data_dir, "images")
        
        os.makedirs(self.images_dir, exist_ok=True)
        self.columns = ["date", "text", "primary_emotion", "intensity", "keywords", "image_path"]

    def load_entries(self) -> pd.DataFrame:
        if not os.path.exists(self.data_path):
            return pd.DataFrame(columns=self.columns)

        df = pd.read_csv(self.data_path)
        if df.empty:
            return pd.DataFrame(columns=self.columns)

        # Ensure all columns exist (for backward compatibility)
        for col in self.columns:
            if col not in df.columns:
                df[col] = ""

        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["keywords"] = df["keywords"].apply(deserialize_keywords)
        # Fill empty image_path with empty string
        df["image_path"] = df["image_path"].fillna("")
        return df

    def append_entry(
        self,
        entry_date: date,
        text: str,
        primary_emotion: str,
        intensity: float,
        keywords: Iterable[str],
        image_path: Optional[str] = None,
    ) -> None:
        """
        Save or update a journal entry. If an entry with the same date exists,
        it will be overwritten with the new entry.
        """
        # Load existing entries
        df = self.load_entries()
        
        # Prepare the new entry
        new_entry = {
            "date": entry_date.isoformat(),
            "text": text,
            "primary_emotion": primary_emotion,
            "intensity": float(intensity),
            "keywords": serialize_keywords(keywords),
            "image_path": image_path or "",
        }
        
        # Remove any existing entry with the same date
        if not df.empty:
            # Ensure dates are date objects for comparison
            df["date"] = pd.to_datetime(df["date"]).dt.date
            df = df[df["date"] != entry_date]
            # Serialize keywords back to strings for saving
            df["keywords"] = df["keywords"].apply(serialize_keywords)
            # Convert dates back to ISO strings for CSV storage
            df["date"] = df["date"].astype(str)
        
        # Add the new entry (already has ISO date string)
        new_df = pd.DataFrame([new_entry])
        df = pd.concat([df, new_df], ignore_index=True)
        
        # Sort by date to keep entries chronological
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        # Convert back to ISO format (YYYY-MM-DD) for CSV storage
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        
        # Save back to CSV
        df.to_csv(self.data_path, index=False)

    def save_image(self, uploaded_file, entry_date: date) -> str:
        """
        Save an uploaded image file and return its path.
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            entry_date: Date of the journal entry
            
        Returns:
            Relative path to the saved image
        """
        if uploaded_file is None:
            return ""
        
        # Generate filename: YYYY-MM-DD_original_filename
        date_str = entry_date.isoformat()
        file_ext = os.path.splitext(uploaded_file.name)[1]
        filename = f"{date_str}_{uploaded_file.name}"
        filepath = os.path.join(self.images_dir, filename)
        
        # Save the file
        with open(filepath, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Return relative path from data directory
        return os.path.join("images", filename)





