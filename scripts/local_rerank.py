"""Run the rerank model on this computer instead of Pinecone, for experiments. Free, Windows only.

python scripts/local_rerank.py setup    once: download 1.2 GB to D:/smartdesk-rerank
python scripts/local_rerank.py start    start the server; Ctrl+C stops it

The bot keeps using Pinecone. Only a terminal with this setting uses the local model:
$env:RERANK_LOCAL_URL = "http://127.0.0.1:8090"
"""

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


def sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    """Keep a file only if its checksum is right. A finished file is not downloaded again."""
    if target.exists() and sha256(target) == expected:
        print(f"already there: {target}")
        return
    print(f"downloading {target.name} ...")
    part = target.with_name(target.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with open(part, "wb") as file:
            file.writelines(response.iter_bytes(1 << 20))
    if sha256(part) != expected:
        part.unlink()
        raise SystemExit(f"wrong checksum, deleted: {target.name}")
    part.replace(target)


def files(folder: Path) -> tuple[Path, Path, Path]:
    model = folder / config.RERANK_LOCAL_MODEL_URL.rsplit("/", 1)[1]
    return folder / "server.zip", folder / "llama.cpp" / "llama-server.exe", model


def setup(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    archive, server, model = files(folder)
    download(config.RERANK_LOCAL_SERVER_URL, archive, config.RERANK_LOCAL_SERVER_SHA256)
    if not server.exists():
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(server.parent)
    download(config.RERANK_LOCAL_MODEL_URL, model, config.RERANK_LOCAL_MODEL_SHA256)
    print("ready: python scripts/local_rerank.py start")


def command(folder: Path) -> list[str]:
    _, server, model = files(folder)
    return [
        *(str(server), "-m", str(model), "--reranking"),
        *("--host", "127.0.0.1", "--port", str(config.RERANK_LOCAL_PORT)),  # this computer only
        *("-ngl", "999"),  # on the graphics card if there is one
        *("-np", "4", "-c", "8192", "-b", "2048", "-ub", "2048"),  # 2048 tokens per pair
        "--no-webui",
    ]


def start(folder: Path) -> int:
    _, server, model = files(folder)
    if not (server.exists() and model.exists()):
        print("not installed yet: python scripts/local_rerank.py setup")
        return 1
    print("In ANOTHER terminal, only for the experiment:")
    print(f'  $env:RERANK_LOCAL_URL = "http://127.0.0.1:{config.RERANK_LOCAL_PORT}"')
    print("Ctrl+C here stops the server.\n")
    try:
        return subprocess.run(command(folder), check=False).returncode
    except KeyboardInterrupt:
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("setup", "start"))
    parser.add_argument("--dir", type=Path, default=config.RERANK_LOCAL_DIR)
    args = parser.parse_args()
    if args.action == "setup":
        setup(args.dir)
        return 0
    return start(args.dir)


if __name__ == "__main__":
    sys.exit(main())
