from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Tuple

USER_DATA_PATH = "data/users.json"


class UserManager:
    """Manages user authentication and registration."""

    def __init__(self, data_path: str = USER_DATA_PATH):
        self.data_path = data_path
        data_dir = os.path.dirname(os.path.abspath(data_path))
        os.makedirs(data_dir, exist_ok=True)

    def _load_users(self) -> Dict[str, Dict[str, str]]:
        """Load users from JSON file."""
        if not os.path.exists(self.data_path):
            return {}
        try:
            with open(self.data_path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}

    def _save_users(self, users: Dict[str, Dict[str, str]]) -> None:
        """Save users to JSON file."""
        with open(self.data_path, "w") as f:
            json.dump(users, f, indent=2)

    def _hash_password(self, password: str) -> str:
        """Hash a password using SHA-256."""
        return hashlib.sha256(password.encode()).hexdigest()

    def register_user(self, username: str, password: str) -> Tuple[bool, str]:
        """
        Register a new user.
        
        Returns:
            (success: bool, message: str)
        """
        if not username or not username.strip():
            return False, "Username cannot be empty."
        
        if not password or len(password) < 4:
            return False, "Password must be at least 4 characters long."
        
        username = username.strip().lower()
        
        users = self._load_users()
        if username in users:
            return False, "Username already exists. Please choose a different one."
        
        password_hash = self._hash_password(password)
        users[username] = {
            "username": username,
            "password_hash": password_hash,
        }
        self._save_users(users)
        
        # Create user's data directory
        user_data_dir = os.path.join("data", username)
        os.makedirs(user_data_dir, exist_ok=True)
        os.makedirs(os.path.join(user_data_dir, "images"), exist_ok=True)
        
        return True, "Registration successful! You can now login."

    def verify_credentials(self, username: str, password: str) -> bool:
        """Verify username and password."""
        if not username or not password:
            return False
        
        users = self._load_users()
        username = username.strip().lower()
        
        if username not in users:
            return False
        
        user = users[username]
        password_hash = self._hash_password(password)
        return user.get("password_hash") == password_hash

    def user_exists(self, username: str) -> bool:
        """Check if a username exists."""
        users = self._load_users()
        return username.strip().lower() in users

