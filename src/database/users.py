import psycopg
from src.database.connection import get_connection


class DuplicateUsernameError(Exception):
    pass


def create_user(username: str, password_hash: str) -> int:

    try:
        with get_connection() as connection:

            result = connection.execute(
                """
                INSERT INTO users (username, password_hash)
                VALUES (%s, %s)
                RETURNING user_id;
                """,
                (username, password_hash)
            )

            user_id = result.fetchone()[0]

    except psycopg.errors.UniqueViolation as error:
        raise DuplicateUsernameError(
            "Unable to create account. Please try a different username."
        ) from error

    return user_id  

def get_user_by_username(username:str):
    with get_connection() as connection:

        result = connection.execute(
            """
            SELECT user_id , username , password_hash
            FROM users
            WHERE username = %s;
            """,
            (username,)
        )

        return result.fetchone() 