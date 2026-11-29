"""Migration checks: the unified project is complete and self-contained."""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"node_modules", ".venv", "venv", "__pycache__", "dist", ".git"}

REQUIRED = [
    "backend/app.py", "backend/api/app.py", "backend/api/auth.py",
    "backend/api/routers/chat.py", "backend/api/routers/documents.py",
    "backend/api/routers/rules.py", "backend/api/routers/approvals.py",
    "backend/api/routers/budgets.py", "backend/api/routers/logs.py",
    "backend/api/routers/tools.py",
    "backend/agent/agent.py", "backend/agent/agent_manager.py", "backend/agent/tool_loop.py",
    "backend/llm/gemini.py",
    "backend/mcp/manager.py", "backend/mcp/registry.py", "backend/mcp/server.py",
    "backend/mcp/transport/stdio_transport.py",
    "backend/mcp/transport/streamble_http_transport.py",
    "backend/mcp/transport/docrag_transport.py",
    "backend/policy/engine.py", "backend/policy/rules.py", "backend/policy/approvals.py",
    "backend/policy/mongo_store.py", "backend/policy/defaults.py",
    "backend/documents/service.py", "backend/documents/store.py",
    "backend/requirements.txt",
    "docrag/mcp_server/server.py", "docrag/mcp_server/__main__.py", "docrag/mcp_server/_asgi.py",
    "docrag/mcp_server/tools/query.py", "docrag/mcp_server/tools/extract.py",
    "docrag/mcp_server/tools/utility.py", "docrag/mcp_server/resources/__init__.py",
    "docrag/mcp_server/services/chunking.py", "docrag/mcp_server/services/retrieval.py",
    "docrag/mcp_server/services/documents.py", "docrag/mcp_server/services/netguard.py",
    "docrag/mcp_server/processors/pdf.py", "docrag/mcp_server/processors/docx.py",
    "docrag/mcp_server/processors/pptx.py", "docrag/mcp_server/processors/xlsx.py",
    "docrag/mcp_server/processors/image.py",
    "docrag/requirements.txt",
    "frontend/package.json", "frontend/src/pages/ChatPage.tsx",
    "frontend/src/pages/RulesPage.tsx", "frontend/src/pages/ApprovalsPage.tsx",
    "frontend/src/pages/BudgetsPage.tsx", "frontend/src/pages/LogsPage.tsx",
    "frontend/src/pages/DashboardPage.tsx", "frontend/src/api/documents.ts",
    "scripts/start_docrag.ps1", "scripts/start_backend.ps1", "scripts/start_all.ps1",
    ".env.example", ".gitignore", "README.md",
]


def _walk(suffixes: tuple[str, ...]):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.endswith(suffixes):
                yield Path(dirpath) / name


@pytest.mark.parametrize("relative", REQUIRED)
def test_required_file_was_migrated(relative: str) -> None:
    assert (ROOT / relative).is_file(), f"missing {relative}"


def test_no_vcs_or_virtualenv_directories_were_copied() -> None:
    offenders = []
    for dirpath, dirnames, _ in os.walk(ROOT):
        for d in list(dirnames):
            if d == ".git":
                offenders.append(os.path.join(dirpath, d))
            if d == "node_modules":
                dirnames.remove(d)  # installed locally by npm, not copied; don't descend
    assert offenders == []
    # Virtualenvs may be *created* here by scripts/setup.ps1, but a copied one
    # would still point at its original location.
    for cfg in ROOT.glob("**/pyvenv.cfg"):
        if "node_modules" in cfg.parts:
            continue
        assert "armoriq2" not in cfg.read_text(errors="ignore")
        assert "MCP_SERVER" not in cfg.read_text(errors="ignore")


def test_no_source_file_references_the_original_repositories() -> None:
    pattern = re.compile(r"armoriq2|genai[\\/]+MCP_SERVER|0_placements[\\/]+genai", re.IGNORECASE)
    allowed = {"build_env.py", "test_migration.py", "README.md"}
    hits = []
    for path in _walk((".py", ".ts", ".tsx", ".js", ".json", ".ps1", ".ini", ".toml", ".txt")):
        if path.name in allowed or "docs" in path.parts or "legacy" in path.parts:
            continue
        if path.name == "package-lock.json":
            continue
        if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
            hits.append(str(path.relative_to(ROOT)))
    assert hits == [], f"references to the original repos: {hits}"


def test_no_secret_file_or_runtime_artifacts_from_the_sources() -> None:
    assert not (ROOT / "backend" / ".env").exists()
    assert not (ROOT / "docrag" / "mcp_server" / "request_logs").exists()
    assert not (ROOT / "docrag" / "mcp_server" / "temp_files").exists()
    assert not (ROOT / "docrag" / "client").exists(), "the second chatbot must not be migrated"


def test_env_example_has_no_real_secrets() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    real = {}
    env = ROOT / ".env"
    if env.is_file():
        from dotenv import dotenv_values
        secret_like = ("KEY", "PASS", "TOKEN", "USER", "HOST_URI", "SECRET")
        real = {
            k: v for k, v in dotenv_values(env).items()
            if v and len(v) >= 8 and any(marker in k for marker in secret_like)
        }
    for name, value in real.items():
        assert value not in text, f".env.example contains the real value of {name}"


def test_gitignore_excludes_secrets_and_generated_data() -> None:
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for needle in (".env", ".venv", "node_modules", "docrag/storage", "docrag/indexes",
                   "docrag/cache", "docrag/logs", "__pycache__"):
        assert needle in text, f".gitignore does not cover {needle}"


def test_backend_imports_from_the_new_root() -> None:
    for module in ("backend.app", "backend.api.dependencies", "backend.mcp.registry",
                   "backend.documents.service", "backend.policy.engine"):
        mod = importlib.import_module(module)
        assert Path(mod.__file__).resolve().is_relative_to(ROOT)


def test_backend_does_not_import_docrag_code() -> None:
    """The integration must be MCP-only: no Python import of mcp_server from backend."""
    offenders = []
    for path in (ROOT / "backend").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"^\s*(from|import)\s+(mcp_server|docrag)\b", text, re.MULTILINE):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_paths_do_not_depend_on_the_working_directory(tmp_path) -> None:
    """Config resolves the project root from file locations, not the CWD."""
    code = (
        "import sys; sys.path[:0] = [r'%s', r'%s'];"
        "from backend.core.config import PROJECT_ROOT, ENV_FILE;"
        "from mcp_server.core import config as c;"
        "print(PROJECT_ROOT); print(c.PROJECT_ROOT); print(c.STORAGE_PATH); print(c.FAISS_INDEX_PATH)"
    ) % (ROOT, ROOT / "docrag")
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr[-800:]
    lines = [l.strip() for l in out.stdout.strip().splitlines() if l.strip()][-4:]
    assert Path(lines[0]) == ROOT and Path(lines[1]) == ROOT
    assert Path(lines[2]).is_relative_to(ROOT) and Path(lines[3]).is_relative_to(ROOT)
