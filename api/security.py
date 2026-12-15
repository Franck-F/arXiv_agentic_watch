import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash

ALGORITHM = "HS256"
TOKEN_TTL = timedelta(minutes=30)

password_hash = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
_DUMMY_HASH = password_hash.hash("dummy-password")


def authenticate(username: str, password: str) -> bool:
    expected_user = os.environ["API_USER"]
    user_ok = secrets.compare_digest(username, expected_user)
    hashed = os.environ["API_PASSWORD_HASH"] if user_ok else _DUMMY_HASH
    pw_ok = password_hash.verify(password, hashed)
    return user_ok and pw_ok


def create_token(username: str) -> str:
    exp = datetime.now(timezone.utc) + TOKEN_TTL
    return jwt.encode({"sub": username, "exp": exp}, os.environ["JWT_SECRET"], algorithm=ALGORITHM)


def current_user(token: str = Depends(oauth2_scheme)) -> str:
    try:
        payload = jwt.decode(token, os.environ["JWT_SECRET"], algorithms=[ALGORITHM])
    except jwt.InvalidTokenError:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Jeton invalide ou expiré",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload["sub"]