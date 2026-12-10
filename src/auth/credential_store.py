
import keyring


SERVICE_NAME = "Butterfly"
ACTIVE_USER_KEY = "active_username"


def save_tokens(
    username: str,
    access_token: str,
    refresh_token: str
) -> None:
    #Store access and refresh tokens

    keyring.set_password(
        SERVICE_NAME,
        f"{username}:access_token",
        access_token
    )

    keyring.set_password(
        SERVICE_NAME,
        f"{username}:refresh_token",
        refresh_token
    )


def get_tokens(username: str) -> tuple[str, str] | None:
    #Retrieve access and refresh tokens

    access_token = keyring.get_password(
        SERVICE_NAME,
        f"{username}:access_token"
    )

    refresh_token = keyring.get_password(
        SERVICE_NAME,
        f"{username}:refresh_token"
    )

    if access_token is None or refresh_token is None:
        return None

    return access_token, refresh_token


def delete_tokens(username: str) -> None:
    #Delete access and refresh tokens

    for token_type in ("access_token", "refresh_token"):
        credential_name = f"{username}:{token_type}"

        try:
            keyring.delete_password(
                SERVICE_NAME,
                credential_name
            )
        except keyring.errors.PasswordDeleteError:
            pass


def save_active_user(username: str) -> None:
    #Remember which Butterfly account is currently active

    keyring.set_password(
        SERVICE_NAME,
        ACTIVE_USER_KEY,
        username
    )


def get_active_user() -> str | None:
    #Retrieve the currently active Butterfly username

    return keyring.get_password(
        SERVICE_NAME,
        ACTIVE_USER_KEY
    )


def delete_active_user() -> None:
    #Forget the locally stored active username

    try:
        keyring.delete_password(
            SERVICE_NAME,
            ACTIVE_USER_KEY
        )
    except keyring.errors.PasswordDeleteError:
        pass
