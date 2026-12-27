"""Prepare the text for the "Secrets" field of Streamlit Community Cloud (Step 18, Windows).

python scripts/cloud_secrets.py

Copies the keys from .env and a new demo password to the clipboard. The keys are not printed
and not written to a file. Only the password is shown: write it down, visitors need it.
"""

import json
import secrets
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

REQUIRED = ("pinecone_api_key", "deepseek_api_key")


def to_toml(keys: config.Secrets, password: str) -> str:
    """Only what the online app needs: VAST_API_KEY can rent servers, so it stays here."""
    values = {
        "PINECONE_API_KEY": keys.pinecone_api_key.get_secret_value(),
        "DEEPSEEK_API_KEY": keys.deepseek_api_key.get_secret_value(),
        "LANGSMITH_API_KEY": keys.langsmith_api_key.get_secret_value(),
        "LANGSMITH_TRACING": str(keys.langsmith_tracing).lower(),
        "LANGSMITH_PROJECT": keys.langsmith_project,
        "APP_PASSWORD": password,
    }
    # In quotes, also "true": Streamlit passes on only texts and numbers.
    return "".join(f"{name} = {json.dumps(value)}\n" for name, value in values.items() if value)


def main() -> int:
    keys = config.get_secrets()
    empty = [name.upper() for name in REQUIRED if not getattr(keys, name).get_secret_value()]
    if empty:
        print(f"Empty in .env: {', '.join(empty)}")
        return 1
    password = secrets.token_urlsafe(12)
    try:
        subprocess.run(["clip"], input=to_toml(keys, password), text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"The clipboard does not work: {type(error).__name__}")
        return 1
    print("Copied. Now press Ctrl+V in the Secrets field on share.streamlit.io.")
    print("Do not paste it anywhere else: it contains your keys.")
    print(f"Demo password (write it down): {password}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
