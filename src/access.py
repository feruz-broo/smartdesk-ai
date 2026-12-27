"""Who may use the app (Step 18): one shared password for the online demo.

- a password is set: every visitor must type it;
- no password and a .env file: your own computer, open;
- no password and no .env file: a server without its settings, closed. A forgotten
  password must not open the demo to everybody, because questions cost money.
"""

import hmac
from typing import Literal

from src import config


def access_mode() -> Literal["open", "password", "closed"]:
    password = config.get_secrets().app_password.get_secret_value()
    if password:
        return "password" if len(password) >= config.APP_PASSWORD_MIN_CHARS else "closed"
    return "open" if config.ENV_FILE.exists() else "closed"


def password_ok(typed: str) -> bool:
    right = config.get_secrets().app_password.get_secret_value()
    # compare_digest takes the same time for every wrong password
    return bool(right) and hmac.compare_digest(typed.encode("utf-8"), right.encode("utf-8"))
