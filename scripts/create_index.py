"""Create the Pinecone index this app needs (one dense vector field, 1536 dims, cosine).

Usage (PowerShell, from the project folder, with .env filled in):
    python scripts/create_index.py

Uses PINECONE_API_KEY and PINECONE_INDEX_NAME from .env. Does nothing if the index
already exists, and never deletes anything. Optional: PINECONE_CLOUD, PINECONE_REGION,
PINECONE_VECTOR_FIELD (default field name: embedding).
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

os.environ["PINECONE_API_MODE"] = "documents"

from rag import vector_store as vs  # noqa: E402

name = vs.get_index_name()
if vs.get_pinecone().has_index(name):
    print(f"Index '{name}' already exists. Nothing to do. "
          "Pick a new PINECONE_INDEX_NAME if it was created with the wrong settings.")
    sys.exit(0)

vs.ensure_index()
print(f"Created index '{name}'. Waiting until it is ready...")
for _ in range(60):
    if vs.get_pinecone().describe_index(name).status.ready:
        print("Ready.")
        break
    time.sleep(3)
else:
    print("Still starting up; check the Pinecone console and retry in a minute.")
