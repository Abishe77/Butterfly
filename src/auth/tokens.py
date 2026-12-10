import secrets
import hashlib
import hmac


def generate_token() -> str:
    return secrets.token_urlsafe(32)

def hash_token(token : str)-> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def verify_token(token: str, stored_hash: bytes) -> bool:
    calculated_hash = hash_token(token)

    return hmac.compare_digest(
        calculated_hash,
        stored_hash
    )
