## MindfulDiary

MindfulDiary is an AI‑powered emotional journaling system that helps users:

- **Write daily journal entries**
- **Automatically analyze emotions** (primary emotion, intensity, and keywords)
- **Visualize mood trends over time**
- **See weekly and quarterly summaries** (dominant emotions, stability, best/worst days, common stressors)
- **Ask reflective questions** to an AI assistant grounded in their own data

### Features in this MVP

- **Streamlit web app** with a single‑page, human‑centered UI
- **BERT-based emotion analysis** using fine-tuned HuggingFace models for accurate emotion detection
- **Local storage** of journal entries and analysis results in a CSV (easily swappable for a DB)
- **Time‑series mood visualization** and basic statistics
- **LLM‑based reflective assistant** using OpenAI (or any compatible) API

### Setup

1. **Install dependencies** (preferably in a virtual environment):

```bash
pip install -r requirements.txt
```

2. **Set environment variables** (optional):

Create a `.env` file:

```bash
OPENAI_API_KEY=your_api_key_here  # For the reflective assistant
EMOTION_MODEL=bhadresh-savani/bert-base-uncased-emotion  # Optional: override emotion model
```

**Note:** The emotion model will be automatically downloaded from HuggingFace on first use. This may take a few minutes and requires internet connectivity.

3. **Run the app**:

```bash
streamlit run app.py
```

Then open the provided URL in your browser.

### Architecture Overview

- `app.py`: Streamlit UI and high‑level orchestration
- `emotion_model.py`: BERT-based emotion analyzer using HuggingFace transformers
- `storage.py`: Persistence of journal entries and derived metrics
- `analytics.py`: Trend computation and weekly/quarterly summaries
- `assistant.py`: AI reflective assistant grounded in stored data

### Emotion Model

The app uses a fine-tuned BERT model (`bhadresh-savani/bert-base-uncased-emotion`) for emotion classification. The model:
- Detects 6 emotion categories: sadness, joy, love, anger, fear, surprise
- Provides confidence-based intensity scores (0.0 to 1.0)
- Extracts relevant keywords from journal entries
- Falls back to rule-based analysis if the model fails to load

You can switch to alternative models by setting the `EMOTION_MODEL` environment variable:
- `j-hartmann/emotion-english-distilroberta-base` (7 emotions, faster)
- `SamLowe/roberta-base-go_emotions` (28 emotions, more granular)


