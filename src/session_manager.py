import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

SESSION_DIR = PROJECT_DIR / ".butterfly"
SESSION_FILE = SESSION_DIR / "session.json"


def create_session_directory():
    SESSION_DIR.mkdir(parents=True, exist_ok=True)


def save_session(user_id: int, username: str):
    create_session_directory()

    session = {
        "user_id": user_id,
        "username": username
    }

    with SESSION_FILE.open("w", encoding="utf-8") as file:
        json.dump(session, file, indent=4)