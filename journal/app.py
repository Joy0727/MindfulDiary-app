import os
import hashlib
import html
import json
from datetime import datetime, date
from typing import Optional

import importlib

import pandas as pd
import streamlit as st

px = None
try:  # pragma: no cover
    px = importlib.import_module("plotly.express")
except ImportError:
    px = None

from analytics import (
    compute_daily_trend,
    compute_period_summary,
    compute_emotion_distribution,
    filter_by_days,
    PeriodType,
)
from assistant import ReflectiveAssistant
from emotion_model import EmotionAnalyzer
from storage import JournalStorage
from user_manager import UserManager


@st.cache_resource
def get_user_manager() -> UserManager:
    return UserManager()


def get_storage(username: Optional[str] = None) -> JournalStorage:
    """Get storage instance for the current user."""
    return JournalStorage(username=username)


@st.cache_resource
def get_emotion_analyzer() -> EmotionAnalyzer:
    # Loads a fine-tuned BERT model from HuggingFace for emotion classification
    # Model is lazy-loaded on first use to avoid blocking app startup
    return EmotionAnalyzer()


@st.cache_resource
def get_assistant(_storage: JournalStorage, _analyzer: EmotionAnalyzer) -> ReflectiveAssistant:
    return ReflectiveAssistant(storage=_storage, analyzer=_analyzer)


def configure_page() -> None:
    st.set_page_config(
        page_title="Mindful Diary",
        page_icon="🐶",
        layout="wide",
    )
    inject_custom_css()


def inject_custom_css() -> None:
    """Inject custom CSS for cute dog-themed blue gradient design."""
    st.markdown(
        """
        <link href="https://fonts.googleapis.com/css2?family=Baloo+2:wght@400;500;600;700;800&display=swap" rel="stylesheet">
        <style>
            /* Global Styles - Baloo 2 font */
            * {
                font-family: 'Baloo 2', cursive !important;
            }
            
            /* Soft sky-blue to light-orange gradient background */
            .stApp {
                background: linear-gradient(135deg, #87ceeb 0%, #b0e0e6 25%, #ffd4a3 50%, #ffb347 75%, #ffa07a 100%);
                background-size: 400% 400%;
                animation: gradientShift 20s ease infinite;
                background-attachment: fixed;
            }
            
            @keyframes gradientShift {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }
            
            /* Main container */
            .main .block-container {
                background: rgba(255, 255, 255, 0.98);
                border-radius: 25px;
                padding: 2.5rem;
                box-shadow: 0 10px 40px rgba(0, 0, 0, 0.15);
                backdrop-filter: blur(10px);
                border: 3px solid #ffb347;
            }
            
            /* Headers - dark navy for readability */
            h1, h2, h3, h4, h5, h6 {
                color: #1a1a2e !important;
                font-weight: 700 !important;
                text-shadow: 1px 1px 2px rgba(255, 255, 255, 0.5);
            }
            
            /* Buttons - sky-blue to orange gradient */
            .stButton > button {
                background: linear-gradient(135deg, #87ceeb 0%, #ffb347 100%);
                color: #1a1a2e;
                border: none;
                border-radius: 20px;
                padding: 0.6rem 1.8rem;
                font-weight: 700;
                font-size: 1rem;
                box-shadow: 0 4px 15px rgba(255, 179, 71, 0.4);
                transition: all 0.3s ease;
            }
            
            .stButton > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 25px rgba(255, 179, 71, 0.5);
                background: linear-gradient(135deg, #ffb347 0%, #87ceeb 100%);
            }
            
            /* Tabs */
            .stTabs [data-baseweb="tab-list"] {
                gap: 10px;
            }
            
            .stTabs [data-baseweb="tab"] {
                background: rgba(255, 255, 255, 0.8);
                border-radius: 20px 20px 0 0;
                padding: 12px 24px;
                font-weight: 600;
                color: #1a1a2e;
                font-size: 1rem;
            }
            
            .stTabs [aria-selected="true"] {
                background: linear-gradient(135deg, #87ceeb 0%, #ffb347 100%);
                color: #1a1a2e;
            }
            
            /* Input fields */
            .stTextInput > div > div > input,
            .stTextArea > div > div > textarea,
            .stDateInput > div > div > input {
                border-radius: 15px;
                border: 2px solid #ffb347;
                padding: 0.6rem;
                font-family: 'Baloo 2', cursive !important;
                color: #1a1a2e;
            }
            
            /* Cards for summaries */
            .summary-card {
                background: #ffffff;
                border-radius: 20px;
                padding: 2rem;
                margin: 1rem 0;
                box-shadow: 0 5px 20px rgba(255, 179, 71, 0.2);
                border: 2px solid #ffe4b5;
                transition: all 0.3s ease;
            }
            
            .summary-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 8px 30px rgba(255, 179, 71, 0.3);
                border-color: #ffb347;
            }
            
            .summary-card h4 {
                color: #1a1a2e;
                margin-bottom: 1.5rem;
                font-size: 1.4rem;
                font-weight: 700;
                display: flex;
                align-items: center;
                gap: 0.5rem;
                padding-bottom: 0.75rem;
                border-bottom: 2px solid #ffe4b5;
            }
            
            .summary-item {
                padding: 1rem 1.25rem;
                margin: 0.75rem 0;
                background: linear-gradient(135deg, #fff8e7 0%, #ffffff 100%);
                border-radius: 15px;
                border-left: 5px solid #ffb347;
                box-shadow: 0 2px 8px rgba(255, 179, 71, 0.1);
                transition: all 0.2s ease;
            }
            
            .summary-item:hover {
                background: linear-gradient(135deg, #ffe4b5 0%, #fff8e7 100%);
                border-left-color: #ff8c00;
            }
            
            .summary-label {
                font-weight: 700;
                color: #1a1a2e;
                display: inline-block;
                min-width: 180px;
                font-size: 1rem;
            }
            
            .summary-value {
                color: #2d3436;
                font-weight: 600;
                font-size: 1rem;
            }
            
            /* Info boxes */
            .stInfo {
                background: rgba(255, 179, 71, 0.15);
                border-left: 4px solid #ffb347;
                border-radius: 15px;
                color: #1a1a2e;
            }
            
            /* Success messages */
            .stSuccess {
                background: rgba(0, 184, 148, 0.15);
                border-left: 4px solid #00b894;
                border-radius: 15px;
                color: #1a1a2e;
            }
            
            /* Warning messages */
            .stWarning {
                background: rgba(255, 193, 7, 0.15);
                border-left: 4px solid #ffc107;
                border-radius: 15px;
                color: #1a1a2e;
            }
            
            /* Error messages */
            .stError {
                background: rgba(220, 53, 69, 0.15);
                border-left: 4px solid #dc3545;
                border-radius: 15px;
                color: #1a1a2e;
            }
            
            /* Expander - clean, simple styling */
            [data-testid="stExpander"] {
                margin-bottom: 2rem !important;
                margin-top: 1rem !important;
            }

            /* Style the header container */
            .streamlit-expanderHeader {
                background: linear-gradient(135deg, #87ceeb 0%, #ffb347 100%) !important;
                color: #1a1a2e !important;
                border-radius: 15px !important;
                padding: 1.2rem 1.5rem !important;
                font-weight: 700 !important;
                margin-bottom: 0.5rem !important;
                display: flex !important;
                align-items: center !important;
                gap: 0.5rem !important;
                position: relative !important;
            }

            /* Hide ALL direct label children of the header */
            .streamlit-expanderHeader > label {
                display: none !important;
            }

            /* Hide ALL nested labels inside the header */
            .streamlit-expanderHeader label {
                display: none !important;
            }

            /* Show only the FIRST markdown container - this is the actual text */
            .streamlit-expanderHeader > div[data-testid="stMarkdownContainer"]:first-of-type {
                display: block !important;
                flex: 1 !important;
                line-height: 1.5 !important;
                position: relative !important;
                z-index: 1 !important;
            }
            
            /* Allow all content inside the visible markdown container to display normally */
            .streamlit-expanderHeader > div[data-testid="stMarkdownContainer"]:first-of-type * {
                display: revert !important;
            }

            /* Hide ALL other markdown containers (duplicates) */
            .streamlit-expanderHeader > div[data-testid="stMarkdownContainer"]:not(:first-of-type),
            .streamlit-expanderHeader div[data-testid="stMarkdownContainer"]:not(:first-of-type) {
                display: none !important;
            }

            /* Hide all direct span and p children of header (duplicates) */
            .streamlit-expanderHeader > span,
            .streamlit-expanderHeader > p {
                display: none !important;
            }

            /* Ensure the arrow icon displays correctly on the right */
            .streamlit-expanderHeader svg {
                flex-shrink: 0 !important;
                margin-left: auto !important;
                position: relative !important;
                z-index: 2 !important;
            }

            /* Content spacing */
            .streamlit-expanderContent {
                padding-top: 1rem !important;
                padding-bottom: 1rem !important;
            }

                        
            /* Checkbox */
            .stCheckbox > label {
                font-weight: 600;
                color: #1a1a2e;
                font-size: 1rem;
            }
            
            /* File uploader */
            .stFileUploader > div {
                border-radius: 15px;
                border: 2px dashed #ffb347;
                background: rgba(255, 179, 71, 0.05);
            }
            
            /* Caption and text - dark navy for readability */
            .stCaption, p, span, div {
                font-family: 'Baloo 2', cursive !important;
                color: #1a1a2e;
            }
            
            /* Radio buttons */
            .stRadio > label {
                font-weight: 600;
                color: #1a1a2e;
                font-family: 'Baloo 2', cursive !important;
            }
            
            /* All text elements - ensure dark readable color */
            body, .stMarkdown, .stText {
                color: #1a1a2e !important;
            }
            
            /* Table and data display */
            table, td, th {
                color: #1a1a2e !important;
            }
            
            /* Journal entry cards - always visible */
            .journal-entry-card {
                background: #ffffff;
                border-radius: 20px;
                padding: 2rem;
                margin: 1.5rem 0;
                box-shadow: 0 5px 20px rgba(255, 179, 71, 0.2);
                border: 2px solid #ffe4b5;
                transition: all 0.3s ease;
            }
            
            .journal-entry-card:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 30px rgba(255, 179, 71, 0.3);
                border-color: #ffb347;
            }
            
            .journal-entry-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 1.5rem;
                padding-bottom: 1rem;
                border-bottom: 2px solid #ffe4b5;
            }
            
            .journal-entry-title {
                color: #1a1a2e;
                font-size: 1.5rem;
                font-weight: 700;
                margin: 0;
            }
            
            .journal-entry-emotion {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                background: linear-gradient(135deg, #fff8e7 0%, #ffffff 100%);
                padding: 0.5rem 1rem;
                border-radius: 15px;
                border-left: 4px solid #ffb347;
                font-weight: 600;
                color: #1a1a2e;
            }
            
            .journal-entry-content {
                margin: 1rem 0;
                color: #2d3436;
                line-height: 1.6;
            }
            
            .journal-entry-keywords {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin: 1rem 0;
            }
            
            .journal-keyword-tag {
                background: linear-gradient(135deg, #87ceeb 0%, #ffb347 100%);
                color: #1a1a2e;
                padding: 0.4rem 0.8rem;
                border-radius: 12px;
                font-size: 0.9rem;
                font-weight: 600;
            }
            
            .journal-entry-image {
                margin-top: 1rem;
                border-radius: 15px;
                overflow: hidden;
                box-shadow: 0 3px 10px rgba(0, 0, 0, 0.1);
            }
            
            /* Style images that appear after journal entry cards */
            .journal-entry-card + div[data-testid="stImage"] {
                margin-top: -1.5rem;
                margin-bottom: 1.5rem;
                padding: 0 2rem;
            }
            
            .journal-entry-card + div[data-testid="stImage"] img {
                border-radius: 15px;
                box-shadow: 0 3px 10px rgba(0, 0, 0, 0.1);
            }
            
            /* Modal overlay */
            .modal-overlay {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0, 0, 0, 0.5);
                display: flex;
                justify-content: center;
                align-items: center;
                z-index: 9999;
                backdrop-filter: blur(5px);
            }
            
            /* Modal card */
            .modal-card {
                background: #ffffff;
                border-radius: 20px;
                padding: 2rem;
                max-width: 600px;
                width: 90%;
                max-height: 80vh;
                overflow-y: auto;
                box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
                border: 3px solid #ffb347;
                position: relative;
                animation: modalFadeIn 0.3s ease;
            }
            
            @keyframes modalFadeIn {
                from {
                    opacity: 0;
                    transform: scale(0.9);
                }
                to {
                    opacity: 1;
                    transform: scale(1);
                }
            }
            
            .modal-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 1.5rem;
                padding-bottom: 1rem;
                border-bottom: 2px solid #ffe4b5;
            }
            
            .modal-title {
                color: #1a1a2e;
                font-size: 1.5rem;
                font-weight: 700;
                margin: 0;
            }
            
            .modal-close-btn {
                background: linear-gradient(135deg, #87ceeb 0%, #ffb347 100%);
                color: #1a1a2e;
                border: none;
                border-radius: 50%;
                width: 40px;
                height: 40px;
                font-size: 1.5rem;
                font-weight: 700;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.3s ease;
                box-shadow: 0 2px 8px rgba(255, 179, 71, 0.3);
            }
            
            .modal-close-btn:hover {
                transform: rotate(90deg);
                background: linear-gradient(135deg, #ffb347 0%, #87ceeb 100%);
                box-shadow: 0 4px 12px rgba(255, 179, 71, 0.5);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0;">
            <h1 style="color: #1a1a2e; margin-bottom: 0.5rem;">🐶 Mindful Diary 🐾</h1>
            <p style="color: #1a1a2e; font-size: 1.1rem; margin: 0; opacity: 0.8;">
                Your friendly emotional journaling companion
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def login_register_screen(user_manager: UserManager) -> Optional[str]:
    """
    Display login/register screen. Returns username if login successful, None otherwise.
    """
    # Initialize session state
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "current_username" not in st.session_state:
        st.session_state["current_username"] = None
    if "show_register" not in st.session_state:
        st.session_state["show_register"] = False
    
    # If already logged in, return username
    if st.session_state.get("logged_in") and st.session_state.get("current_username"):
        return st.session_state["current_username"]
    
    st.markdown(
        """
        <div style="text-align: center; padding: 2rem 0;">
            <h1 style="color: #1a1a2e; margin-bottom: 0.5rem;">🐶 Mindful Diary 🐾</h1>
            <p style="color: #1a1a2e; font-size: 1.1rem; margin: 0; opacity: 0.8;">
                Your friendly emotional journaling companion
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Toggle between login and register
    if st.session_state.get("show_register"):
        st.markdown("### 🔐 Register New Account")
        
        with st.form("register_form"):
            new_username = st.text_input("Username", placeholder="Choose a username")
            new_password = st.text_input("Password", type="password", placeholder="Create a password (min 4 characters)")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Confirm your password")
            
            col1, col2 = st.columns(2)
            with col1:
                register_submit = st.form_submit_button("Register", type="primary", use_container_width=True)
            with col2:
                back_to_login = st.form_submit_button("Back to Login", use_container_width=True)
        
        if back_to_login:
            st.session_state["show_register"] = False
            st.rerun()
        
        if register_submit:
            if not new_username or not new_password:
                st.error("Please fill in all fields.")
            elif new_password != confirm_password:
                st.error("Passwords do not match. Please try again.")
            else:
                success, message = user_manager.register_user(new_username, new_password)
                if success:
                    st.success(message)
                    st.session_state["show_register"] = False
                    st.rerun()
                else:
                    st.error(message)
    else:
        st.markdown("### 🔐 Login")
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            
            col1, col2 = st.columns(2)
            with col1:
                login_submit = st.form_submit_button("Login", type="primary", use_container_width=True)
            with col2:
                show_register = st.form_submit_button("Create Account", use_container_width=True)
        
        if show_register:
            st.session_state["show_register"] = True
            st.rerun()
        
        if login_submit:
            if not username or not password:
                st.error("Please enter both username and password.")
            else:
                if user_manager.verify_credentials(username, password):
                    st.session_state["logged_in"] = True
                    st.session_state["current_username"] = username.strip().lower()
                    st.success(f"Welcome back, {username}! 🎉")
                    st.rerun()
                else:
                    st.error("Invalid username or password. Please try again.")
    
    return None


# Entry password management - user-specific
def get_entry_passwords_path(username: Optional[str]) -> str:
    """Get entry passwords path for a user."""
    if username:
        return os.path.join("data", username, "entry_passwords.json")
    return "data/entry_passwords.json"


def load_entry_passwords(username: Optional[str] = None) -> dict:
    """Load entry passwords from JSON file. Returns dict mapping date (ISO string) to password hash."""
    passwords_path = get_entry_passwords_path(username)
    if not os.path.exists(passwords_path):
        return {}
    try:
        with open(passwords_path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return {}


def save_entry_password(entry_date: date, password: str, username: Optional[str] = None) -> None:
    """Save hashed password for an entry."""
    passwords = load_entry_passwords(username)
    date_str = entry_date.isoformat()
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    passwords[date_str] = password_hash
    
    passwords_path = get_entry_passwords_path(username)
    os.makedirs(os.path.dirname(passwords_path), exist_ok=True)
    with open(passwords_path, "w") as f:
        json.dump(passwords, f, indent=2)


def verify_entry_password(entry_date: date, password: str, username: Optional[str] = None) -> bool:
    """Verify password for an entry."""
    passwords = load_entry_passwords(username)
    date_str = entry_date.isoformat()
    if date_str not in passwords:
        return False
    
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    return passwords[date_str] == password_hash


def is_entry_locked(entry_date: date, username: Optional[str] = None) -> bool:
    """Check if an entry is locked."""
    passwords = load_entry_passwords(username)
    date_str = entry_date.isoformat()
    return date_str in passwords


def remove_entry_password(entry_date: date, username: Optional[str] = None) -> None:
    """Remove password for an entry (unlock it)."""
    passwords = load_entry_passwords(username)
    date_str = entry_date.isoformat()
    if date_str in passwords:
        del passwords[date_str]
        passwords_path = get_entry_passwords_path(username)
        with open(passwords_path, "w") as f:
            json.dump(passwords, f, indent=2)


def render_journal_entry_card(entry: dict, entry_date: date, username: Optional[str] = None) -> None:
    """Render a single journal entry as a card-style layout."""
    emoji = get_emotion_emoji(entry["primary_emotion"])
    date_str = entry_date.strftime("%B %d, %Y")
    is_locked = is_entry_locked(entry_date, username)
    lock_icon = "🔒" if is_locked else ""
    
    # Build keywords HTML
    keywords_html = ""
    keywords = entry.get("keywords", [])
    # Handle both list and string formats
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()] if keywords else []
    if keywords:
        keywords_tags = "".join([
            f'<span class="journal-keyword-tag">{html.escape(str(kw))}</span>'
            for kw in keywords if kw
        ])
        if keywords_tags:
            keywords_html = f'<div class="journal-entry-keywords">{keywords_tags}</div>'
    
    # Escape HTML and convert newlines to <br> for text content
    escaped_text = html.escape(str(entry.get('text', ''))).replace('\n', '<br>')
    escaped_emotion = html.escape(str(entry.get('primary_emotion', '')))
    
    # Render the card header and content using HTML
    st.markdown(
        f"""
        <div class="journal-entry-card">
            <div class="journal-entry-header">
                <h3 class="journal-entry-title">📅 Journal Entry – {date_str} {lock_icon} {emoji}</h3>
            </div>
            <div class="journal-entry-emotion">
                <span>😊 Primary Emotion:</span>
                <strong>{escaped_emotion.title()}</strong>
                <span style="margin-left: 1rem;">📊 Intensity:</span>
                <strong>{entry['intensity']:.2f}</strong>
            </div>
            <div class="journal-entry-content">
                <strong>📝 Journal Text:</strong>
                <p>{escaped_text}</p>
            </div>
            {keywords_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Display image using Streamlit's native component (outside HTML card for better compatibility)
    if entry.get("image_path") and entry["image_path"]:
        if username:
            image_full_path = os.path.join("data", username, entry["image_path"])
        else:
            image_full_path = os.path.join("data", entry["image_path"])
        if os.path.exists(image_full_path):
            st.image(image_full_path, caption=f"Image from {date_str}", use_container_width=True)


def generate_insights(entry: dict, entry_date: date, df: pd.DataFrame) -> str:
    """Generate insights for a single journal entry."""
    emotion = entry["primary_emotion"].lower()
    intensity = entry["intensity"]
    
    # Basic insights based on emotion and intensity
    insights = []
    
    # Emotion-specific insights
    if emotion in ["joy", "happiness", "love"]:
        if intensity > 0.7:
            insights.append("Your emotions today are very positive with high intensity!")
        elif intensity > 0.5:
            insights.append("Your emotions today are relatively positive.")
        else:
            insights.append("Your emotions today lean positive, but with lower intensity.")
    elif emotion in ["sadness", "sad"]:
        if intensity > 0.7:
            insights.append("Your emotional intensity is high today, and you may need some self-care.")
        else:
            insights.append("Your emotions today lean toward sadness, but with moderate intensity.")
    elif emotion in ["anger", "angry"]:
        insights.append("Your emotions today show some anger, which may be a normal response to certain situations.")
    elif emotion in ["fear", "anxiety"]:
        insights.append("Your emotions today show some anxiety or worry, which is understandable.")
    elif emotion in ["calm", "peaceful", "neutral"]:
        insights.append("Your emotions today are relatively calm and stable.")
    else:
        insights.append("Your emotional state today is worth noting.")
    
    # Intensity-based insights
    if intensity > 0.8:
        insights.append("Emotional intensity is very high; consider paying attention to your feelings and taking appropriate rest.")
    elif intensity < 0.3:
        insights.append("Emotional intensity is relatively low; this may be a relatively calm day.")
    
    # Compare with recent entries if available
    if not df.empty:
        recent_df = df[df["date"] < entry_date].sort_values("date", ascending=False).head(7)
        if not recent_df.empty:
            avg_recent_intensity = recent_df["intensity"].mean()
            if intensity > avg_recent_intensity + 0.2:
                insights.append("Compared to recent days, your emotional intensity today is significantly higher.")
            elif intensity < avg_recent_intensity - 0.2:
                insights.append("Compared to recent days, your emotional intensity today is significantly lower.")
    
    return " ".join(insights) if insights else "Keep recording your emotions; this will help you better understand yourself."


def render_today_analysis_card(entry: dict, entry_date: date, username: Optional[str] = None, df: pd.DataFrame = None) -> None:
    """Render a single day's analysis card with all details expanded."""
    emoji = get_emotion_emoji(entry["primary_emotion"])
    date_str = entry_date.strftime("%B %d, %Y")
    is_locked = is_entry_locked(entry_date, username)
    lock_icon = "🔒" if is_locked else ""
    
    # Get keywords
    keywords = entry.get("keywords", [])
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()] if keywords else []
    
    # Generate insights
    insights = generate_insights(entry, entry_date, df if df is not None else pd.DataFrame())
    
    # Escape HTML
    escaped_text = html.escape(str(entry.get('text', ''))).replace('\n', '<br>')
    escaped_emotion = html.escape(str(entry.get('primary_emotion', '')))
    escaped_insights = html.escape(insights)
    
    # Build keywords HTML as a single string
    keywords_section = ""
    if keywords:
        keywords_tags = "".join([
            '<span class="journal-keyword-tag" style="margin-right: 0.5rem; margin-bottom: 0.5rem;">' + 
            html.escape(str(kw)) + 
            '</span>'
            for kw in keywords if kw
        ])
        keywords_section = (
            '<div class="summary-item" style="display: flex; flex-direction: column;">'
            '<span class="summary-label" style="margin-bottom: 0.75rem;">🔑 Keywords:</span>'
            '<div style="display: flex; flex-wrap: wrap; margin-top: 0;">' +
            keywords_tags +
            '</div>'
            '</div>'
        )
    else:
        keywords_section = (
            '<div class="summary-item">'
            '<span class="summary-label">🔑 Keywords:</span>'
            '<span class="summary-value">None</span>'
            '</div>'
        )
    
    # Build complete HTML as a single string to avoid Streamlit wrapping issues
    html_content = (
        '<div class="summary-card">'
        '<h4>📅 Journal Entry – ' + date_str + ' ' + lock_icon + ' ' + emoji + '</h4>'
        '<div class="summary-item" style="margin-top: 1rem;">'
        '<span class="summary-label">📅 Date:</span>'
        '<span class="summary-value">' + date_str + '</span>'
        '</div>'
        '<div class="summary-item">'
        '<span class="summary-label">' + emoji + ' Emotion:</span>'
        '<span class="summary-value">' + escaped_emotion.title() + '</span>'
        '</div>'
        '<div class="summary-item">'
        '<span class="summary-label">📊 Mood Score:</span>'
        '<span class="summary-value">' + f"{entry['intensity']:.2f}" + '</span>'
        '</div>'
        + keywords_section +
        '<div class="summary-item">'
        '<span class="summary-label">💭 Insights:</span>'
        '<span class="summary-value">' + escaped_insights + '</span>'
        '</div>'
        '<div style="margin-top: 1.5rem; padding-top: 1rem; border-top: 2px solid #ffe4b5;">'
        '<strong style="color: #1a1a2e; font-size: 1.1rem;">📝 Journal Text:</strong>'
        '<p style="color: #2d3436; line-height: 1.6; margin-top: 0.5rem;">' + escaped_text + '</p>'
        '</div>'
        '</div>'
    )
    
    # Render the complete analysis card
    st.markdown(html_content, unsafe_allow_html=True)
    
    # Display image if available
    if entry.get("image_path") and entry["image_path"]:
        if username:
            image_full_path = os.path.join("data", username, entry["image_path"])
        else:
            image_full_path = os.path.join("data", entry["image_path"])
        if os.path.exists(image_full_path):
            st.image(image_full_path, caption=f"Image from {date_str}", use_container_width=True)


def journaling_section(storage: JournalStorage, analyzer: EmotionAnalyzer) -> None:
    st.markdown("#### Daily Journal")
    today = date.today()

    with st.form("journal_form"):
        entry_date = st.date_input("Date", value=today)
        text = st.text_area(
            "How are you feeling today?",
            placeholder="Write freely about your day, emotions, and experiences...",
            height=200,
        )
        uploaded_image = st.file_uploader(
            "Upload an image (optional)",
            type=["png", "jpg", "jpeg", "gif", "webp"],
            help="Add a photo to remember this day",
        )
        
        # Entry lock option
        lock_entry = st.checkbox("🔒 Lock this entry with a password", value=False)
        entry_password = ""
        if lock_entry:
            entry_password = st.text_input(
                "Entry Password",
                type="password",
                placeholder="Enter password to lock this entry",
                help="This password will be required to view this entry later",
            )
        
        submitted = st.form_submit_button("Save entry and analyze")

    if submitted and text.strip():
        # Validate password if locking
        if lock_entry:
            if not entry_password or len(entry_password) < 4:
                st.error("Please enter a password with at least 4 characters to lock the entry.")
                return
        
        # Save image if uploaded
        image_path = ""
        if uploaded_image is not None:
            image_path = storage.save_image(uploaded_image, entry_date)
        
        analysis = analyzer.analyze(text)
        storage.append_entry(
            entry_date=entry_date,
            text=text,
            primary_emotion=analysis["primary_emotion"],
            intensity=analysis["intensity"],
            keywords=analysis["keywords"],
            image_path=image_path,
        )
        
        # Save entry password if locking (get username from session state)
        username = st.session_state.get("current_username")
        if lock_entry and entry_password:
            save_entry_password(entry_date, entry_password, username)
        elif not lock_entry and is_entry_locked(entry_date, username):
            # If unchecking lock, remove password
            remove_entry_password(entry_date, username)
        
        lock_status = "🔒 locked" if lock_entry else "unlocked"
        st.success(f"Entry saved and analyzed. Entry is {lock_status}.")
        
        # Force page refresh to update all sections including summaries
        st.rerun()
    
    # Display today's analysis card
    st.markdown("---")
    st.markdown("#### 📖 View Today's Analysis")
    
    df = storage.load_entries()
    username = st.session_state.get("current_username")
    today = date.today()
    
    if df.empty:
        st.info("📝 No journal entries yet. Start writing to see your entries here!")
    else:
        # Find today's entry
        today_entry = None
        for _, row in df.iterrows():
            if row["date"] == today:
                today_entry = row
                break
        
        if today_entry is not None:
            entry = {
                "primary_emotion": today_entry["primary_emotion"],
                "intensity": today_entry["intensity"],
                "keywords": today_entry.get("keywords", []),
                "text": today_entry["text"],
                "image_path": today_entry.get("image_path", ""),
            }
            render_today_analysis_card(entry, today, username, df)
        else:
            st.info(f"📝 No journal entry found for today ({today.strftime('%B %d, %Y')}). Create an entry above to see your analysis here!")


def trends_section(storage: JournalStorage) -> None:
    """
    Display mood trends based on the latest journal entries.
    This section automatically updates whenever new entries are added.
    """
    st.markdown("#### Mood Trends")
    # Load the latest entries (always fresh, no caching)
    df = storage.load_entries()
    if df.empty:
        st.info("No entries yet. Your mood trends will appear here once you start journaling.")
        return

    if px is None:
        st.error("Plotly is not installed. Please run `pip install plotly`.")
        return

    # Time range selector
    time_range = st.radio(
        "Select time range:",
        options=[7, 30, 365],
        format_func=lambda x: f"Last {x} days",
        horizontal=True,
        key="trend_time_range",
    )

    # Filter data by selected time range
    filtered_df = filter_by_days(df, time_range)
    if filtered_df.empty:
        st.info(f"No entries found in the last {time_range} days.")
        return

    # Compute trends and distribution
    trend_df = compute_daily_trend(filtered_df, include_overall=True)
    emotion_dist = compute_emotion_distribution(filtered_df)

    if trend_df.empty:
        st.info("Not enough data to compute trends yet.")
        return

    # Create side-by-side layout for charts
    col1, col2 = st.columns([2, 1])

    with col1:
        # Line chart with per-emotion and overall trend
        fig_line = px.line(
            trend_df,
            x="date",
            y="intensity",
            color="primary_emotion",
            markers=True,
            title=f"Daily Emotion Intensity (Last {time_range} Days)",
            labels={"intensity": "Intensity", "date": "Date", "primary_emotion": "Emotion"},
        )
        
        # Style the overall trend line differently (thicker, dashed)
        if "Overall Mood Trend" in trend_df["primary_emotion"].values:
            for trace in fig_line.data:
                if trace.name == "Overall Mood Trend":
                    trace.line.width = 3
                    trace.line.dash = "dash"
        
        fig_line.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=50, b=10),
            hovermode="x unified",
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02,
            ),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with col2:
        # Pie chart for emotion distribution
        if not emotion_dist.empty:
            fig_pie = px.pie(
                emotion_dist,
                values="count",
                names="emotion",
                title=f"Emotion Distribution (Last {time_range} Days)",
                labels={"count": "Count", "emotion": "Emotion"},
            )
            fig_pie.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>",
            )
            fig_pie.update_layout(
                height=400,
                margin=dict(l=10, r=10, t=50, b=10),
                showlegend=True,
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No emotion data available for pie chart.")


def summaries_section(storage: JournalStorage) -> None:
    """
    Display dynamically generated summaries based on the latest journal entries.
    This section automatically updates whenever new entries are added.
    """
    st.markdown("#### 📊 Summaries")
    st.caption("💡 Summaries update automatically with each new journal entry")
    
    # Load the latest entries (always fresh, no caching)
    df = storage.load_entries()
    if df.empty:
        st.info("🐾 Write a few entries to unlock weekly and quarterly summaries.")
        return

    col1, col2 = st.columns(2)
    with col1:
        weekly = compute_period_summary(df, PeriodType.WEEK)
        if "message" in weekly:
            st.info(weekly["message"])
        else:
            st.markdown(
                f"""
                <div class="summary-card">
                    <h4>🐱 Last 7 Days</h4>
                    <div class="summary-item">
                        <span class="summary-label">📝 Entries:</span>
                        <span class="summary-value">{weekly.get('entries', 0)}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">😊 Dominant Emotion:</span>
                        <span class="summary-value">{weekly.get('dominant_emotion', 'N/A').title()}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">📈 Average Intensity:</span>
                        <span class="summary-value">{weekly.get('average_intensity', 0):.2f}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">⚖️ Stability Score:</span>
                        <span class="summary-value">{weekly.get('stability_score', 0):.2f}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">⭐ Best Day:</span>
                        <span class="summary-value">{weekly.get('best_day', 'N/A')} ({weekly.get('best_day_emotion', 'N/A').title()})</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">💙 Worst Day:</span>
                        <span class="summary-value">{weekly.get('worst_day', 'N/A')} ({weekly.get('worst_day_emotion', 'N/A').title()})</span>
                    </div>
                    {f'<div class="summary-item"><span class="summary-label">🎯 Common Stressors:</span><span class="summary-value">{", ".join(weekly.get("common_stressors", [])) if weekly.get("common_stressors") else "None"}</span></div>' if weekly.get("common_stressors") else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )
    
    with col2:
        quarterly = compute_period_summary(df, PeriodType.QUARTER)
        if "message" in quarterly:
            st.info(quarterly["message"])
        else:
            st.markdown(
                f"""
                <div class="summary-card">
                    <h4>🐶 Last 90 Days</h4>
                    <div class="summary-item">
                        <span class="summary-label">📝 Entries:</span>
                        <span class="summary-value">{quarterly.get('entries', 0)}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">😊 Dominant Emotion:</span>
                        <span class="summary-value">{quarterly.get('dominant_emotion', 'N/A').title()}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">📈 Average Intensity:</span>
                        <span class="summary-value">{quarterly.get('average_intensity', 0):.2f}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">⚖️ Stability Score:</span>
                        <span class="summary-value">{quarterly.get('stability_score', 0):.2f}</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">⭐ Best Day:</span>
                        <span class="summary-value">{quarterly.get('best_day', 'N/A')} ({quarterly.get('best_day_emotion', 'N/A').title()})</span>
                    </div>
                    <div class="summary-item">
                        <span class="summary-label">💙 Worst Day:</span>
                        <span class="summary-value">{quarterly.get('worst_day', 'N/A')} ({quarterly.get('worst_day_emotion', 'N/A').title()})</span>
                    </div>
                    {f'<div class="summary-item"><span class="summary-label">🎯 Common Stressors:</span><span class="summary-value">{", ".join(quarterly.get("common_stressors", [])) if quarterly.get("common_stressors") else "None"}</span></div>' if quarterly.get("common_stressors") else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )


def assistant_section(assistant: ReflectiveAssistant) -> None:
    st.markdown("#### Reflective Assistant")
    st.caption(
        'Ask questions like "Why was I more anxious this week?" or '
        '"What patterns do you notice in my stress levels?"'
    )
    question = st.text_input(
        "Your question to the assistant",
        placeholder="Type a reflective question about your emotions, patterns, or triggers...",
    )
    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
            return
        with st.spinner("Thinking with your data..."):
            answer = assistant.answer(question)
        st.markdown("**Assistant's reflection**")
        st.write(answer)


def get_emotion_emoji(emotion: str) -> str:
    """Map emotion to emoji for calendar display."""
    emotion_lower = emotion.lower()
    emoji_map = {
        "joy": "😊",
        "happiness": "😊",
        "love": "❤️",
        "sadness": "😢",
        "sad": "😢",
        "anger": "😠",
        "angry": "😠",
        "fear": "😨",
        "anxiety": "😰",
        "surprise": "😲",
        "calm": "😌",
        "peaceful": "😌",
        "neutral": "😐",
    }
    return emoji_map.get(emotion_lower, "📝")


def render_calendar_modal_card(entry: dict, entry_date: date, username: Optional[str] = None) -> None:
    """Render a modal-style pop-up card for calendar entry view."""
    emoji = get_emotion_emoji(entry["primary_emotion"])
    date_str = entry_date.strftime("%B %d, %Y")
    is_locked = is_entry_locked(entry_date, username)
    lock_icon = "🔒" if is_locked else ""
    
    # Get keywords
    keywords = entry.get("keywords", [])
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()] if keywords else []
    
    # Escape HTML
    escaped_text = html.escape(str(entry.get('text', ''))).replace('\n', '<br>')
    escaped_emotion = html.escape(str(entry.get('primary_emotion', '')))
    
    # Build keywords HTML
    keywords_html = ""
    if keywords:
        keywords_tags = "".join([
            '<span class="journal-keyword-tag" style="margin-right: 0.5rem; margin-bottom: 0.5rem;">' +
            html.escape(str(kw)) +
            '</span>'
            for kw in keywords if kw
        ])
        keywords_html = (
            '<div style="display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem;">' +
            keywords_tags +
            '</div>'
        )
    else:
        keywords_html = '<div style="margin-top: 0.5rem; color: #2d3436;">No keywords</div>'
    
    # Build complete HTML as a single string
    html_content = (
        '<div style="display: flex; justify-content: center; margin: 2rem 0;">'
        '<div class="summary-card" style="max-width: 600px; width: 100%; position: relative;">'
        '<div class="modal-header">'
        '<h4 class="modal-title">📅 ' + date_str + ' ' + lock_icon + ' ' + emoji + '</h4>'
        '</div>'
        '<div class="summary-item">'
        '<span class="summary-label">' + emoji + ' Emotion:</span>'
        '<span class="summary-value">' + escaped_emotion.title() + '</span>'
        '</div>'
        '<div class="summary-item">'
        '<span class="summary-label">📝 Journal Entry:</span>'
        '<div style="margin-top: 0.5rem; color: #2d3436; line-height: 1.6;">' + escaped_text + '</div>'
        '</div>'
        '<div class="summary-item">'
        '<span class="summary-label">🔑 Keywords:</span>'
        + keywords_html +
        '</div>'
        '</div>'
        '</div>'
    )
    
    # Render the modal card
    st.markdown(html_content, unsafe_allow_html=True)
    
    # Close button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("✕ Close", key="close_modal", use_container_width=True):
            st.session_state["calendar_modal_date"] = None
            st.rerun()


def emotion_calendar_section(storage: JournalStorage) -> None:
    st.markdown("#### Emotion Calendar")
    st.caption("Click on a date to view the full journal entry")
    
    username = st.session_state.get("current_username")
    
    df = storage.load_entries()
    if df.empty:
        st.info("No entries yet. Your emotion calendar will appear here once you start journaling.")
        return
    
    # Create a dictionary mapping dates to entries
    entries_dict = {}
    for _, row in df.iterrows():
        entries_dict[row["date"]] = row
    
    # Get date range for calendar
    min_date = df["date"].min()
    max_date = df["date"].max()
    today = date.today()
    
    # Initialize session state for calendar date selection from buttons
    if "calendar_selected_date" not in st.session_state:
        st.session_state["calendar_selected_date"] = None
    
    # Check if a date was clicked from the calendar grid
    date_to_show = st.session_state.get("calendar_selected_date")
    if date_to_show is None:
        date_to_show = today
    elif date_to_show not in entries_dict:
        # If selected date has no entry, default to today or latest entry
        date_to_show = today if today in entries_dict else max_date
    
    # Display calendar-like grid
    st.markdown("**Select a date to view entry:**")
    selected_date = st.date_input(
        "Date",
        value=date_to_show,
        min_value=min_date,
        max_value=max_date,
        key="calendar_date_picker",
    )
    
    # Clear the button-selected date after the widget has been created
    # This prevents it from affecting the widget on the next render
    if st.session_state.get("calendar_selected_date") is not None:
        st.session_state["calendar_selected_date"] = None
    
    # Show entry for selected date
    if selected_date in entries_dict:
        entry = entries_dict[selected_date]
        entry_locked = is_entry_locked(selected_date, username)
        
        st.markdown("---")
        st.markdown(f"### {selected_date.strftime('%B %d, %Y')}")
        
        # Check if entry is locked
        if entry_locked:
            # Initialize session state for password verification
            password_key = f"entry_password_{selected_date.isoformat()}"
            if password_key not in st.session_state:
                st.session_state[password_key] = None
            
            # Check if password was already verified
            if st.session_state.get(password_key) != "verified":
                st.warning("🔒 This entry is locked. Please enter the password to view it.")
                with st.form(f"unlock_entry_{selected_date.isoformat()}"):
                    password = st.text_input("Entry Password", type="password", key=f"pwd_input_{selected_date.isoformat()}")
                    submitted = st.form_submit_button("Unlock Entry")
                    
                    if submitted:
                        if verify_entry_password(selected_date, password, username):
                            st.session_state[password_key] = "verified"
                            st.success("Entry unlocked! 🔓")
                            st.rerun()
                        else:
                            st.error("Incorrect password. Please try again.")
                return  # Don't show entry content until unlocked
            else:
                # Password verified, show unlock button
                if st.button("🔒 Lock Entry", key=f"relock_{selected_date.isoformat()}"):
                    st.session_state[password_key] = None
                    st.rerun()
        
        # Display emoji
        emoji = get_emotion_emoji(entry["primary_emotion"])
        st.markdown(f"**Emotion**: {emoji} {entry['primary_emotion'].title()} (intensity: {entry['intensity']:.2f})")
        
        # Display text
        st.markdown("**Journal Entry:**")
        st.write(entry["text"])
        
        # Display keywords
        if entry["keywords"]:
            st.markdown("**Keywords:** " + ", ".join(entry["keywords"]))
        
        # Display image if available
        if entry.get("image_path") and entry["image_path"]:
            if username:
                image_full_path = os.path.join("data", username, entry["image_path"])
            else:
                image_full_path = os.path.join("data", entry["image_path"])
            if os.path.exists(image_full_path):
                st.markdown("**Image:**")
                st.image(image_full_path, caption=f"Image from {selected_date}", use_container_width=True)
    else:
        st.info(f"No entry found for {selected_date.strftime('%B %d, %Y')}")
    
    # Show calendar grid view
    st.markdown("---")
    st.markdown("**Calendar Overview:**")
    
    # Initialize session state for modal entry view
    if "calendar_modal_date" not in st.session_state:
        st.session_state["calendar_modal_date"] = None
    
    # Create a simple grid showing all entries with emojis
    calendar_df = df[["date", "primary_emotion"]].copy()
    calendar_df["emoji"] = calendar_df["primary_emotion"].apply(get_emotion_emoji)
    calendar_df = calendar_df.sort_values("date", ascending=False)
    
    # Display modal card if a date was selected
    if st.session_state.get("calendar_modal_date") is not None:
        modal_date = st.session_state["calendar_modal_date"]
        if modal_date in entries_dict:
            entry = entries_dict[modal_date]
            entry_locked = is_entry_locked(modal_date, username)
            
            # Check lock status for modal
            modal_password_key = f"modal_password_{modal_date.isoformat()}"
            if modal_password_key not in st.session_state:
                st.session_state[modal_password_key] = None
            
            # Check if entry is locked and password not verified
            if entry_locked and st.session_state.get(modal_password_key) != "verified":
                # Show password prompt in modal style
                st.markdown(
                    '<div style="display: flex; justify-content: center; margin: 2rem 0;">'
                    '<div class="summary-card" style="max-width: 600px; width: 100%;">'
                    '<h4>🔒 Locked Entry</h4>'
                    '<p style="color: #2d3436; margin-bottom: 1rem;">This entry is locked. Please enter the password to view it.</p>'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True
                )
                
                with st.form(f"unlock_modal_{modal_date.isoformat()}"):
                    password = st.text_input("Entry Password", type="password", key=f"modal_pwd_{modal_date.isoformat()}")
                    col1, col2 = st.columns(2)
                    with col1:
                        submitted = st.form_submit_button("Unlock Entry", use_container_width=True)
                    with col2:
                        if st.form_submit_button("✕ Close", use_container_width=True):
                            st.session_state["calendar_modal_date"] = None
                            st.rerun()
                    
                    if submitted:
                        if verify_entry_password(modal_date, password, username):
                            st.session_state[modal_password_key] = "verified"
                            st.success("Entry unlocked! 🔓")
                            st.rerun()
                        else:
                            st.error("Incorrect password. Please try again.")
            else:
                # Entry is unlocked or password verified - show modal card
                entry_dict = {
                    "primary_emotion": entry["primary_emotion"],
                    "intensity": entry["intensity"],
                    "keywords": entry.get("keywords", []),
                    "text": entry["text"],
                    "image_path": entry.get("image_path", ""),
                }
                render_calendar_modal_card(entry_dict, modal_date, username)
        else:
            # Entry not found - show message in modal style
            st.markdown(
                '<div style="display: flex; justify-content: center; margin: 2rem 0;">'
                '<div class="summary-card" style="max-width: 600px; width: 100%;">'
                '<h4>📅 ' + modal_date.strftime('%B %d, %Y') + '</h4>'
                '<p style="color: #2d3436;">📝 No journal entry found for this date.</p>'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )
            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                if st.button("✕ Close", key="close_modal_no_entry", use_container_width=True):
                    st.session_state["calendar_modal_date"] = None
                    st.rerun()
    
    # Display as cards in a grid
    num_cols = 5
    num_rows = (len(calendar_df) + num_cols - 1) // num_cols
    
    for row_idx in range(num_rows):
        cols = st.columns(num_cols)
        for col_idx in range(num_cols):
            entry_idx = row_idx * num_cols + col_idx
            if entry_idx < len(calendar_df):
                row = calendar_df.iloc[entry_idx]
                with cols[col_idx]:
                    date_str = row["date"].strftime("%m/%d")
                    emoji = row["emoji"]
                    is_locked = is_entry_locked(row["date"], username)
                    lock_indicator = " 🔒" if is_locked else ""
                    with st.container():
                        st.markdown(f"**{date_str}**{lock_indicator}")
                        st.markdown(f"### {emoji}")
                        if st.button("View", key=f"view_{row['date']}"):
                            st.session_state["calendar_modal_date"] = row["date"]
                            st.rerun()


def main() -> None:
    configure_page()
    
    # Get user manager
    user_manager = get_user_manager()
    
    # Check login state first
    username = login_register_screen(user_manager)
    
    if username is None:
        return  # Stay on login/register screen
    
    # User is logged in, show main app
    render_header()
    
    # Show current user and logout button
    col1, col2 = st.columns([4, 1])
    with col1:
        st.caption(f"Logged in as: **{username}**")
    with col2:
        if st.button("🚪 Logout", key="logout_button", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["current_username"] = None
            # Clear any cached resources
            st.cache_resource.clear()
            st.rerun()
    
    st.markdown("---")
    
    # Get user-specific storage
    storage = get_storage(username=username)
    analyzer = get_emotion_analyzer()
    assistant = get_assistant(storage, analyzer)

    # Create tabs for better organization
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Journal", "📊 Trends", "📅 Calendar", "💭 Assistant"])

    with tab1:
        journaling_section(storage, analyzer)

    with tab2:
        col_trend, col_summary = st.columns([3, 2])
        with col_trend:
            trends_section(storage)
        with col_summary:
            summaries_section(storage)

    with tab3:
        emotion_calendar_section(storage)

    with tab4:
        assistant_section(assistant)


if __name__ == "__main__":
    main()



