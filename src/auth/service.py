
from src.user_manager import authenticate_user
from src.auth.tokens import generate_token, hash_token

from src.database.sessions import (
    create_session,
    verify_session,
    refresh_session
)

from src.database.users import get_user_by_username


def login_user(
    username: str,
    password: str
) -> tuple[str, str] | None:

    user_id = authenticate_user(username, password)

    if user_id is None:
        return None

    access_token = generate_token()
    refresh_token = generate_token()

    create_session(
        user_id=user_id,
        access_token_hash=hash_token(access_token),
        refresh_token_hash=hash_token(refresh_token)
    )

    return access_token, refresh_token


def refresh_user_session(
    old_refresh_token: str,
    expected_user_id: int
) -> tuple[str, str] | None:

    new_access_token = generate_token()
    new_refresh_token = generate_token()

    result = refresh_session(
        refresh_token_hash=hash_token(old_refresh_token),
        new_access_token_hash=hash_token(new_access_token),
        new_refresh_token_hash=hash_token(new_refresh_token),
        expected_user_id=expected_user_id
    )

    if result is None:
        return None

    return new_access_token, new_refresh_token


def restore_user_session(
    username: str,
    access_token: str,
    refresh_token: str
) -> tuple[str, str] | None:

    user = get_user_by_username(username)

    if user is None:
        return None

    expected_user_id = user[0]

    # First, try the existing access token.
    session = verify_session(access_token)

    if session is not None:
        session_user_id, session_id = session

        if session_user_id != expected_user_id:
            return None

        return access_token, refresh_token

    # Otherwise, attempt refresh with the expected identity.
    return refresh_user_session(
        old_refresh_token=refresh_token,
        expected_user_id=expected_user_id
    )
