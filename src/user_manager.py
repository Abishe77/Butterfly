import re
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError
from src.database.users import get_user_by_username

password_hasher = PasswordHasher()

def validate_username(username : str) -> bool:
    pattern = r"^[a-zA-Z0-9_]{3,20}$"

    return bool(re.fullmatch(pattern, username))

def validate_password(password: str) -> tuple[bool, list[str]]:
    errors = []

    if len(password) < 8:
        errors.append("At least 8 characters required.")

    if not re.search(r"[a-z]", password):
        errors.append("At least one lowercase letter required.")

    if not re.search(r"[A-Z]", password):
        errors.append("At least one uppercase letter required.")

    if not re.search(r"[0-9]", password):
        errors.append("At least one digit required.")

    if not re.search(r"[^a-zA-Z0-9]", password):
        errors.append("At least one special character required.")

    return len(errors) == 0, errors

def hash_password(password: str) -> str:
    return password_hasher.hash(password)

def verify_password(password: str, stored_hash: str) -> bool:
    try:
        return password_hasher.verify(stored_hash, password)

    except (VerifyMismatchError, VerificationError):
        return False


def authenticate_user(username: str, password: str) -> int | None:

    user = get_user_by_username(username)

    if user is None:
        return None

    user_id, stored_username, stored_hash = user

    if verify_password(password, stored_hash):
        return user_id

    return None    