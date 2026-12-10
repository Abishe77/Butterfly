
import typer
from typing import Annotated

from src.user_manager import (
    validate_username,
    validate_password,
    hash_password
)

from src.database.users import (
    create_user,
    DuplicateUsernameError
)


users_app = typer.Typer(
    help="Create and manage Butterfly user accounts."
)


@users_app.command()
def register(
    username: Annotated[
        str,
        typer.Argument(help="Choose a username.")
    ]
):
    password = typer.prompt(
        "Enter a password",
        hide_input=True,
        confirmation_prompt=True
    )

    # Validate username
    if not validate_username(username):
        typer.echo(
            "Invalid username. Use 3-20 characters containing "
            "only letters, numbers, and underscores.",
            err=True
        )
        raise typer.Exit(code=1)

    # Validate password
    is_valid, errors = validate_password(password)

    if not is_valid:
        for error in errors:
            typer.echo(error, err=True)

        raise typer.Exit(code=1)

    # Hash password
    password_hash = hash_password(password)

    # Store user in database
    try:
        user_id = create_user(username, password_hash)

    except DuplicateUsernameError:
        typer.echo(
            "Unable to create account. Please try a different username.",
            err=True
        )
        raise typer.Exit(code=1)

    typer.echo("Account created successfully!")
    typer.echo("You can now log in using your username.")
