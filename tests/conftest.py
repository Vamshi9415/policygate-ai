"""Shared fixtures for the integrated-platform test suite.

Two kinds of tests live here:

* **Offline** tests (default) use in-memory stores and fakes; they need no
  network, database, or running service.
* **Live** tests (``@pytest.mark.live``) talk to the real running services.
  They are skipped automatically when the service they need is not reachable,
  so ``pytest tests`` is always safe to run.

Run everything:      python -m pytest tests
Offline only:        python -m pytest tests -m "not live"
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCRAG_DIR = ROOT / "docrag"
for path in (str(ROOT), str(DOCRAG_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

DOCRAG_URL = (os.getenv("DOCRAG_MCP_URL") or "http://127.0.0.1:8001/mcp").rsplit("/mcp", 1)[0]
BACKEND_URL = "http://{}:{}".format(
    os.getenv("BACKEND_HOST") or "127.0.0.1", os.getenv("BACKEND_PORT") or "8000"
)

FACT_CODENAME = "BLUE HERON 7731"
FACT_BUDGET = "4.2 million dollars"


def make_pdf(text_pages: list[str]) -> bytes:
    """Build a small real PDF (PyMuPDF) with one page per string."""
    import fitz

    doc = fitz.open()
    for text in text_pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 545, 790), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture(scope="session")
def sample_pdf() -> bytes:
    return make_pdf([
        "Project Atlas - Internal Status Report\n\n"
        "This report summarises the state of Project Atlas for the third quarter. "
        f"The internal codename for the launch vehicle is {FACT_CODENAME}. "
        "The programme is led by Dr. Mira Kessler from the Tallinn office.\n\n"
        "Schedule\n\nThe first integration test is planned for the fourteenth of March. "
        "Two earlier dry runs were completed without incident.",
        "Budget\n\n"
        f"The approved budget for Project Atlas is {FACT_BUDGET}, of which roughly "
        "one third has been spent on propulsion hardware. No overrun is expected.\n\n"
        "Risks\n\nThe main open risk is the supplier of the guidance module, whose "
        "delivery has slipped twice. A second supplier is being qualified.",
    ])


@pytest.fixture(scope="session")
def sample_csv() -> bytes:
    return b"Name,Region,Revenue\nAlice,East,120\nBob,West,80\nCarol,East,200\n"


def _reachable(url: str) -> bool:
    import httpx

    try:
        return httpx.get(url, timeout=3.0, trust_env=False).status_code == 200
    except Exception:
        return False


@pytest.fixture(scope="session")
def docrag_live() -> str:
    if not _reachable(f"{DOCRAG_URL}/health"):
        pytest.skip(f"DocRAG is not running at {DOCRAG_URL}")
    return DOCRAG_URL


@pytest.fixture(scope="session")
def docrag_headers() -> dict[str, str]:
    token = os.getenv("DOCRAG_MCP_TOKEN", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


@pytest.fixture(scope="session")
def backend_live() -> str:
    if not _reachable(f"{BACKEND_URL}/api/health"):
        pytest.skip(f"Backend is not running at {BACKEND_URL}")
    return BACKEND_URL


@pytest.fixture(scope="session")
def api_headers() -> dict[str, str]:
    key = os.getenv("BACKEND_API_KEY", "")
    if not key:
        pytest.skip("BACKEND_API_KEY is not configured")
    return {"X-API-Key": key}
