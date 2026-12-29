"""Prepare the text for the "Secrets" field of Streamlit Community Cloud (Step 18, Windows).

python scripts/cloud_secrets.py                    everything, for the first time
python scripts/cloud_secrets.py --qwen https://...  only two more lines, to connect Qwen

Copies the keys from .env and a new demo password to the clipboard. The keys are not printed
and not written to a file. Only the password is shown: write it down, visitors need it.
"""

import argparse
import json
import secrets
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.providers.qwen import is_safe_url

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


def qwen_toml(url: str, key: str) -> str:
    """The lines to add under the others while a rented server runs (deploy/vast.py --public)."""
    if not url.startswith("https://") or not is_safe_url(url):
        raise ValueError("the address must start with https://")
    if not key:
        raise ValueError("QWEN_API_KEY is empty in .env")
    return f"\nQWEN_BASE_URL = {json.dumps(url)}\nQWEN_API_KEY = {json.dumps(key)}\n"


def copy(text: str) -> bool:
    try:
        subprocess.run(["clip"], input=text, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"The clipboard does not work: {type(error).__name__}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qwen", metavar="URL", help="copy only the two lines for Qwen")
    args = parser.parse_args()
    keys = config.get_secrets()
    if args.qwen:
        try:
            text = qwen_toml(args.qwen, keys.qwen_api_key.get_secret_value())
        except ValueError as problem:
            print(problem)
            return 1
        if not copy(text):
            return 1
        print("Copied 2 lines. Add them UNDER the lines that are already in the Secrets field.")
        return 0
    empty = [name.upper() for name in REQUIRED if not getattr(keys, name).get_secret_value()]
    if empty:
        print(f"Empty in .env: {', '.join(empty)}")
        return 1
    password = secrets.token_urlsafe(12)
    if not copy(to_toml(keys, password)):
        return 1
    print("Copied. Now press Ctrl+V in the Secrets field on share.streamlit.io.")
    print("Do not paste it anywhere else: it contains your keys.")
    print(f"Demo password (write it down): {password}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
