"""End-to-end smoke check against the running platform.

    python scripts/smoke_e2e.py [path-to-document]

Uploads a document (a generated sample PDF by default), asks a question whose
answer is in it, and prints which tools the policy engine evaluated.  Reads
BACKEND_API_KEY from the project .env; never prints it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

BASE = "http://{}:{}".format(os.getenv("BACKEND_HOST", "127.0.0.1"), os.getenv("BACKEND_PORT", "8000"))
HEADERS = {"X-API-Key": os.getenv("BACKEND_API_KEY", "")}


def sample_pdf() -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(
        fitz.Rect(50, 50, 545, 790),
        "Project Atlas - Internal Status Report\n\n"
        "The internal codename for the launch vehicle is BLUE HERON 7731. "
        "The approved budget for Project Atlas is 4.2 million dollars. "
        "The programme is led by Dr. Mira Kessler from the Tallinn office.",
        fontsize=11,
    )
    data = doc.tobytes()
    doc.close()
    return data


def main() -> int:
    client = httpx.Client(base_url=BASE, headers=HEADERS, timeout=300, trust_env=False)

    health = client.get("/api/health").json()
    print("health:", health["status"], "| providers:", health["mcp_providers"], "| tools:", health["tools"])

    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        name, data = path.name, path.read_bytes()
        question = "Summarise this document in two sentences."
    else:
        name, data = "atlas-report.pdf", sample_pdf()
        question = "What is the internal codename of the launch vehicle, and what is the approved budget?"

    up = client.post("/api/documents", files={"file": (name, data)})
    print("upload:", up.status_code, {k: up.json().get(k) for k in ("document_id", "status", "chunk_count", "duplicate", "message")})
    if up.status_code not in (200, 201) or up.json().get("status") != "ready":
        return 1
    doc_id = up.json()["document_id"]

    chat = client.post("/api/chat", json={"message": question, "document_ids": [doc_id]})
    print("chat:", chat.status_code)
    if chat.status_code != 200:
        print(chat.text[:500])
        return 1
    body = chat.json()
    print("question:", question)
    print("answer:", body["reply"])

    logs = client.get("/api/logs", params={"conversation_id": body["conversation_id"]}).json()
    print("policy decisions for this conversation:")
    for entry in logs:
        print(f"  {entry['tool_name']:<32} {entry['outcome']:<10} rule={entry['matched_rule_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
