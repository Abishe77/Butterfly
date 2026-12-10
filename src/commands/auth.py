
import typer

from src.auth.service import (
    login_user,
    restore_user_session
)

from src.auth.credential_store import (
    save_tokens,
    get_tokens,
    delete_tokens,
    save_active_user,
    get_active_user,
    delete_active_user
)

from src.database.sessions import revoke_session


def login():
    """Authenticate a Butterfly user and store their session."""

    current_user = get_active_user()

    if current_user is not None:
        typer.echo(
            f"Already logged in as '{current_user}'. "
            "Please log out first."
        )
        raise typer.Exit(code=1)

    username = typer.prompt("Username")
    password = typer.prompt("Password", hide_input=True)

    tokens = login_user(username, password)

    if tokens is None:
        typer.echo(
            "Invalid username or password.",
            err=True
        )
        raise typer.Exit(code=1)

    access_token, refresh_token = tokens

    try:
        save_tokens(username, access_token, refresh_token)
        save_active_user(username)

    except Exception:
        try:
            revoke_session(access_token)
        finally:
            delete_tokens(username)
            delete_active_user()

        typer.echo(
            "Unable to store login credentials.",
            err=True
        )
        raise typer.Exit(code=1)

    typer.echo(f"Successfully logged in as '{username}'.")


def logout():
    """Revoke the active session and remove local credentials."""

    username = get_active_user()

    if username is None:
        typer.echo("No active Butterfly session.")
        raise typer.Exit(code=1)

    tokens = get_tokens(username)

    if tokens is None:
        typer.echo(
            "Session credentials are incomplete. "
            "Please investigate before removing them.",
            err=True
        )
        raise typer.Exit(code=1)

    access_token, refresh_token = tokens

    # Revoke the database session first.
    revoke_session(access_token)

    # Remove local credentials.
    delete_tokens(username)
    delete_active_user()

    typer.echo(f"Successfully logged out '{username}'.")


def restore_active_session():
    """Restore and validate the locally saved Butterfly session."""

    username = get_active_user()

    if username is None:
        typer.echo(
            "Authentication required. Run 'python -m src.cli login'.",
            err=True
        )
        raise typer.Exit(code=1)

    tokens = get_tokens(username)

    if tokens is None:
        delete_tokens(username)
        delete_active_user()

        typer.echo(
            "Saved credentials are incomplete. Please log in again.",
            err=True
        )
        raise typer.Exit(code=1)

    access_token, refresh_token = tokens

    # Validate the existing session or rotate expired tokens.
    restored_tokens = restore_user_session(
        username,
        access_token,
        refresh_token
    )

    if restored_tokens is None:
        delete_tokens(username)
        delete_active_user()

        typer.echo(
            "Your session is invalid or expired. Please log in again.",
            err=True
        )
        raise typer.Exit(code=1)

    # Save replacement tokens if refresh rotation occurred.
    if restored_tokens != tokens:
        new_access_token, new_refresh_token = restored_tokens

        try:
            save_tokens(
                username,
                new_access_token,
                new_refresh_token
            )

        except Exception:
            try:
                revoke_session(new_access_token)
            finally:
                delete_tokens(username)
                delete_active_user()

            typer.echo(
                "Unable to update saved credentials. "
                "Please log in again.",
                err=True
            )
            raise typer.Exit(code=1)

        typer.echo("Session refreshed successfully.")

    typer.echo(f"Authenticated as '{username}'.")
