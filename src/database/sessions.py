
from datetime import datetime, timedelta, timezone

from src.database.connection import get_connection
from src.auth.tokens import hash_token


def create_session(
    user_id: int,
    access_token_hash: bytes,
    refresh_token_hash: bytes
):
    now = datetime.now(timezone.utc)

    access_expiry = now + timedelta(minutes=15)
    refresh_expiry = now + timedelta(days=30)

    with get_connection() as connection:

        result = connection.execute(
            """
            INSERT INTO sessions (
                user_id,
                access_token_hash,
                access_expires_at
            )
            VALUES (%s, %s, %s)
            RETURNING session_id;
            """,
            (user_id, access_token_hash, access_expiry)
        )

        session_id = result.fetchone()[0]

        connection.execute(
            """
            INSERT INTO session_refresh_tokens (
                session_id,
                token_hash,
                expires_at
            )
            VALUES (%s, %s, %s);
            """,
            (session_id, refresh_token_hash, refresh_expiry)
        )

    return session_id


def verify_session(access_token: str):

    access_hash = hash_token(access_token)

    with get_connection() as connection:
        result = connection.execute(
            """
            UPDATE sessions
            SET last_used_at = CURRENT_TIMESTAMP
            WHERE access_token_hash = %s
              AND access_expires_at > CURRENT_TIMESTAMP
              AND revoked_at IS NULL
            RETURNING user_id, session_id;
            """,
            (access_hash,)
        )

        session = result.fetchone()

    if session is None:
        return None

    return session




def refresh_session(
    refresh_token_hash: bytes,
    new_access_token_hash: bytes,
    new_refresh_token_hash: bytes,
    expected_user_id: int
):
    with get_connection() as connection:

        # Find and lock the refresh token and its session.
        # Only accept a session belonging to the expected user.
        result = connection.execute(
            """
            SELECT
                rt.token_id,
                rt.session_id,
                rt.expires_at,
                rt.used_at,
                s.user_id,
                s.revoked_at
            FROM session_refresh_tokens AS rt
            JOIN sessions AS s
                ON rt.session_id = s.session_id
            WHERE rt.token_hash = %s
              AND s.user_id = %s
            FOR UPDATE OF rt, s;
            """,
            (refresh_token_hash, expected_user_id)
        )

        token_record = result.fetchone()

        if token_record is None:
            return None

        (
            token_id,
            session_id,
            expires_at,
            used_at,
            user_id,
            revoked_at
        ) = token_record

        if revoked_at is not None:
            return None

        # Detect refresh-token reuse.
        if used_at is not None:
            connection.execute(
                """
                UPDATE sessions
                SET revoked_at = CURRENT_TIMESTAMP,
                    revoke_reason = 'refresh_token_reuse'
                WHERE session_id = %s
                  AND revoked_at IS NULL;
                """,
                (session_id,)
            )

            return None

        # Reject expired refresh tokens.
        result = connection.execute(
            "SELECT %s > CURRENT_TIMESTAMP;",
            (expires_at,)
        )

        if not result.fetchone()[0]:
            return None

        # Consume the old refresh token.
        connection.execute(
            """
            UPDATE session_refresh_tokens
            SET used_at = CURRENT_TIMESTAMP
            WHERE token_id = %s
              AND used_at IS NULL;
            """,
            (token_id,)
        )

        # Replace the access token.
        connection.execute(
            """
            UPDATE sessions
            SET access_token_hash = %s,
                access_expires_at = CURRENT_TIMESTAMP + INTERVAL '15 minutes',
                last_used_at = CURRENT_TIMESTAMP
            WHERE session_id = %s;
            """,
            (new_access_token_hash, session_id)
        )

        # Create the replacement refresh token.
        connection.execute(
            """
            INSERT INTO session_refresh_tokens (
                session_id,
                token_hash,
                expires_at
            )
            VALUES (
                %s,
                %s,
                CURRENT_TIMESTAMP + INTERVAL '30 days'
            );
            """,
            (session_id, new_refresh_token_hash)
        )

    return user_id, session_id



def revoke_session(access_token: str) -> bool:
    #Revoke a session and all its outstanding refresh tokens

    access_hash = hash_token(access_token)

    with get_connection() as connection:

        result = connection.execute(
            """
            UPDATE sessions
            SET revoked_at = CURRENT_TIMESTAMP,
                revoke_reason = 'logout'
            WHERE access_token_hash = %s
              AND revoked_at IS NULL
            RETURNING session_id;
            """,
            (access_hash,)
        )

        session = result.fetchone()

        if session is None:
            return False

        session_id = session[0]

        # Invalidate all unused refresh tokens belonging to this session.
        connection.execute(
            """
            UPDATE session_refresh_tokens
            SET used_at = CURRENT_TIMESTAMP
            WHERE session_id = %s
              AND used_at IS NULL;
            """,
            (session_id,)
        )

    return True
