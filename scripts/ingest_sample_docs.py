"""Ingest every .txt file in sample_docs/ through POST /ingest.

document_id is the lowercased filename without extension, so re-running overwrites
the same chunks instead of duplicating them.

Run (with the API already up):
  python scripts/ingest_sample_docs.py [API_URL]    # default http://127.0.0.1:8000
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def document_id_for(path: Path) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", path.stem.lower()).strip("-")


def ingest(api_url: str, path: Path) -> int:
    body = {
        "document_id": document_id_for(path),
        "source": path.name,
        "text": path.read_text(encoding="utf-8-sig"),
    }
    request = urllib.request.Request(
        f"{api_url}/ingest",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["chunks_indexed"]


def main() -> None:
    api_url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    total = 0
    files = sorted(DOCS_DIR.glob("*.txt"))
    for path in files:
        count = ingest(api_url, path)
        total += count
        print(f"{path.name:32} document_id={document_id_for(path):28} chunks={count}")
    print(f"{len(files)} files, {total} chunks sent")


if __name__ == "__main__":
    main()
