"""Build data/manifest.csv from the YAML metadata at the top of each document.

Run from the project root:  python scripts/build_manifest.py
"""

import csv
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"
MANIFEST = ROOT / "data" / "manifest.csv"
COLUMNS = ["doc_id", "title", "category", "version", "effective_date", "source"]
FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


def read_metadata(path: Path) -> dict:
    """Return the YAML metadata block of one Markdown document."""
    text = path.read_text(encoding="utf-8")
    match = FRONTMATTER.match(text)
    if not match:
        raise ValueError(f"{path.name}: no metadata block at the top")
    return yaml.safe_load(match.group(1))


def build_rows() -> list[dict]:
    """One manifest row per document, sorted by doc_id."""
    rows = []
    for path in sorted(KB_DIR.glob("*.md")):
        meta = read_metadata(path)
        missing = [c for c in COLUMNS[:-1] if c not in meta]
        if missing:
            raise ValueError(f"{path.name}: missing {', '.join(missing)}")
        row = {c: str(meta[c]) for c in COLUMNS[:-1]}
        row["source"] = path.relative_to(ROOT).as_posix()
        rows.append(row)
    ids = [r["doc_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc_id in data/kb")
    return sorted(rows, key=lambda r: r["doc_id"])


def main() -> None:
    rows = build_rows()
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {MANIFEST.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
