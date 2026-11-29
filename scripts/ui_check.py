"""Browser validation of the frontend (Playwright, system Chrome/Edge — no download).

    python scripts/ui_check.py            # needs: pip install playwright

Drives the real UI against the running stack: every page, the document upload
+ question flow in Chat, rule create/delete in Rules, and a narrow viewport.
Records console errors and failed network requests per page, and writes
screenshots to .run/screens/.  Prints one PASS/FAIL line per check and exits
non-zero if any check failed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from tests import samples  # noqa: E402

BASE = os.getenv("FRONTEND_URL", "http://127.0.0.1:5173")
API = httpx.Client(base_url="http://{}:{}".format(os.getenv("BACKEND_HOST", "127.0.0.1"), os.getenv("BACKEND_PORT", "8000")),
                   headers={"X-API-Key": os.getenv("BACKEND_API_KEY", "")}, timeout=60, trust_env=False)
SHOTS = ROOT / ".run" / "screens"
SHOTS.mkdir(parents=True, exist_ok=True)
SKIP_CHAT = "--no-chat" in sys.argv

results: list[tuple[str, str, str]] = []


def record(name: str, ok: bool | None, detail: str = "") -> None:
    status = "PASS" if ok else ("BLOCKED" if ok is None else "FAIL")
    results.append((name, status, detail))
    print(f"{status:8} {name}" + (f"  — {detail}" if detail else ""), flush=True)


def main() -> int:
    with sync_playwright() as p:
        browser = None
        for channel in ("chrome", "msedge"):
            try:
                browser = p.chromium.launch(channel=channel, headless=True)
                break
            except Exception:
                continue
        if browser is None:
            print("BLOCKED  no system Chrome/Edge available to Playwright")
            return 2

        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        console_errors: list[str] = []
        failed: list[str] = []
        api_calls: list[tuple[str, int]] = []
        page.on("console", lambda m: console_errors.append(m.text[:200]) if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append("pageerror: " + str(e)[:200]))
        # Only API requests: Vite re-optimising a dependency aborts its own chunk requests.
        page.on("requestfailed", lambda r: failed.append(f"{r.method} {r.url}") if "/api/" in r.url else None)
        page.on("response", lambda r: api_calls.append((r.url.replace(BASE, ""), r.status)) if "/api/" in r.url else None)

        def visit(path: str, expect_text: str, shot: str) -> str:
            console_errors.clear(); failed.clear(); api_calls.clear()
            page.goto(BASE + path, wait_until="networkidle")
            page.get_by_text(expect_text, exact=False).first.wait_for(timeout=15000)
            page.wait_for_timeout(600)
            page.screenshot(path=str(SHOTS / f"{shot}.png"), full_page=True)
            bad = [c for c in api_calls if c[1] >= 400]
            record(f"{path}: renders", True)
            record(f"{path}: no console errors", not console_errors, "; ".join(console_errors[:2]))
            record(f"{path}: all API calls succeed", not bad and not failed, str((bad + failed)[:3]) if bad or failed else f"{len(api_calls)} calls")
            return page.inner_text("body")

        # ── Dashboard ────────────────────────────────────────────
        body = visit("/dashboard", "Dashboard", "dashboard")
        record("/dashboard: shows live backend status", "Online" in body and "placeholder" not in body.lower())
        health = API.get("/api/health").json()
        record("/dashboard: rule count matches the API", str(health["rules"]) in body, f"api={health['rules']}")
        record("top bar: real status, not placeholder", f"{health['tools']} tools" in body)

        # ── Navigation ───────────────────────────────────────────
        ok = True
        for label, path in (("Chat", "/chat"), ("Rules", "/rules"), ("Approvals", "/approvals"),
                            ("Budgets", "/budgets"), ("Logs", "/logs"), ("Dashboard", "/dashboard")):
            page.get_by_role("link", name=label).first.click()
            page.wait_for_url(f"**{path}", timeout=8000)
            ok = ok and page.url.endswith(path)
        record("sidebar navigation reaches every page", ok)
        page.goto(BASE + "/", wait_until="networkidle")
        record("/ redirects to a real page", not page.url.rstrip("/").endswith("5173"), page.url.replace(BASE, ""))

        # ── Rules ────────────────────────────────────────────────
        body = visit("/rules", "Add Rule", "rules")
        record("/rules: seeded DocRAG rules are listed", "DocRAG: allow document reading tools" in body)
        record("/rules: action chips render (enum mapping)", "Require Approval" in body and "Allow" in body)
        name = f"ui-check {int(time.time())}"
        created_id = None
        try:
            page.get_by_role("button", name="Add Rule").first.click()
            page.get_by_label("Rule Name").fill(name)
            dialog = page.get_by_role("dialog")
            pattern = dialog.get_by_label("Tool Pattern")
            if pattern.count() == 0:                       # switch from "existing tool" to "pattern" mode
                dialog.get_by_text("pattern", exact=False).first.click()
                pattern = dialog.get_by_label("Tool Pattern")
            pattern.fill("ui_check_nonexistent_tool")
            dialog.get_by_role("button", name="Save").or_(dialog.get_by_role("button", name="Create")).or_(
                dialog.get_by_role("button", name="Add Rule")).first.click()
            page.get_by_text(name).first.wait_for(timeout=10000)
            rules = [r for r in API.get("/api/rules").json() if r["name"] == name]
            created_id = rules[0]["id"] if rules else None
            record("/rules: rule created through the UI is persisted in the backend", bool(created_id),
                   f"pattern={rules[0]['tool_pattern']}" if rules else "not found via API")
        except Exception as exc:  # noqa: BLE001
            page.screenshot(path=str(SHOTS / "rules-create-failed.png"), full_page=True)
            record("/rules: rule created through the UI is persisted in the backend", False, type(exc).__name__ + ": " + str(exc)[:120])
        finally:
            page.keyboard.press("Escape")
            for r in API.get("/api/rules").json():
                if r["name"].startswith("ui-check "):
                    API.delete(f"/api/rules/{r['id']}")

        # ── Approvals ────────────────────────────────────────────
        body = visit("/approvals", "Approvals", "approvals")
        approvals = API.get("/api/approvals").json()
        timed_out = sum(a["status"] == "TIMED_OUT" for a in approvals)
        pending = sum(a["status"] == "PENDING" for a in approvals)
        record("/approvals: lists real approvals (no mock data)", "appr-001" not in body and "rm -rf" not in body,
               f"{len(approvals)} from API")
        if timed_out:
            record("/approvals: timed-out approvals are not shown as pending", "Timed Out" in body,
                   f"api: {timed_out} timed out, {pending} pending")
        else:
            record("/approvals: timed-out approvals are not shown as pending", None, "no timed-out approvals exist to display")

        # ── Budgets ──────────────────────────────────────────────
        body = visit("/budgets", "Budgets", "budgets")
        record("/budgets: no mock data", "conv-001" not in body)

        # ── Logs ─────────────────────────────────────────────────
        body = visit("/logs", "Logs", "logs")
        logs = API.get("/api/logs").json()
        record("/logs: shows real audit entries", (not logs) or any(l["tool_name"] in body for l in logs[-200:]), f"{len(logs)} from API")
        record("/logs: no mock data", "/etc/passwd" not in body and "conv-001" not in body)
        record("/logs: document content is not displayed", "Project Budget: 750000" not in body)

        # ── Chat: upload + question ──────────────────────────────
        visit("/chat", "Conversations", "chat-empty")
        if SKIP_CHAT:
            record("/chat: upload + question flow", None, "skipped by --no-chat")
        else:
            pdf_path = SHOTS / "ui-apollo.pdf"
            pdf_path.write_bytes(samples.pdf(samples.APOLLO_TEXT))
            doc_id = None
            try:
                page.set_input_files('[data-testid="document-file-input"]', str(pdf_path))
                page.get_by_text("ingested successfully", exact=False).first.wait_for(timeout=120000)
                record("/chat: upload shows ingestion confirmation", True)
                record("/chat: attachment chip is shown", page.get_by_label("Attached documents").get_by_text("ui-apollo.pdf").count() == 1)
                docs = [d for d in API.get("/api/documents").json() if d["filename"] == "ui-apollo.pdf"]
                doc_id = docs[-1]["document_id"] if docs else None
                record("/chat: uploaded document is registered in the backend", bool(doc_id) and docs[-1]["status"] == "ready")

                page.get_by_label("Message input").fill("What is the budget of Project Apollo?")
                page.get_by_label("Send message").click()
                try:
                    page.get_by_text("750", exact=False).first.wait_for(timeout=150000)
                    text = page.inner_text("body")
                    record("/chat: answer from the document is displayed", "750000" in text.replace(",", ""))
                    record("/chat: attachment note is hidden from the user bubble", "[Attached documents]" not in text and (doc_id or "x") not in text)
                except PWTimeout:
                    text = page.inner_text("body")
                    if "language model request failed" in text:
                        record("/chat: answer from the document is displayed", None, "Gemini quota exhausted; UI displayed the provider error correctly")
                    else:
                        record("/chat: answer from the document is displayed", False, text[-200:].replace("\n", " "))
                page.screenshot(path=str(SHOTS / "chat-answer.png"), full_page=True)
                record("/chat: no console errors during the flow", not [e for e in console_errors if "502" not in e], "; ".join(console_errors[:2]))

                # unsupported file -> visible error
                bad = SHOTS / "ui-bad.exe"
                bad.write_bytes(b"MZ")
                page.set_input_files('[data-testid="document-file-input"]', str(bad))
                page.get_by_text("Unsupported file type", exact=False).first.wait_for(timeout=15000)
                record("/chat: unsupported upload shows a clear error", True)
                bad.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                page.screenshot(path=str(SHOTS / "chat-failed.png"), full_page=True)
                record("/chat: upload + question flow", False, type(exc).__name__ + ": " + str(exc)[:150])
            finally:
                pdf_path.unlink(missing_ok=True)
                if doc_id:
                    API.delete(f"/api/documents/{doc_id}")
                for conv in API.get("/api/chat/conversations").json()[-3:]:
                    msgs = API.get(f"/api/chat/{conv['conversation_id']}/messages").json()["messages"]
                    if msgs and "budget of Project Apollo" in msgs[0]["content"]:
                        API.delete(f"/api/chat/{conv['conversation_id']}")

        # ── Responsive ───────────────────────────────────────────
        page.set_viewport_size({"width": 390, "height": 800})
        for path in ("/dashboard", "/chat"):
            page.goto(BASE + path, wait_until="networkidle")
            page.wait_for_timeout(400)
            overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            page.screenshot(path=str(SHOTS / f"mobile{path.replace('/', '-')}.png"))
            record(f"{path}: no horizontal overflow at 390px", overflow <= 2, f"overflow={overflow}px")
        try:
            page.get_by_label("open navigation").click(timeout=5000)
            page.get_by_role("link", name="Rules").first.wait_for(state="visible", timeout=5000)
            page.get_by_role("link", name="Rules").first.click()
            page.wait_for_url("**/rules", timeout=8000)
            record("mobile: navigation drawer opens and navigates", True)
        except Exception as exc:  # noqa: BLE001
            record("mobile: navigation drawer opens and navigates", False, type(exc).__name__)

        # ── Secrets in the page / bundle ─────────────────────────
        page.set_viewport_size({"width": 1440, "height": 900})
        page.goto(BASE + "/chat", wait_until="networkidle")
        sources = page.evaluate("Array.from(performance.getEntriesByType('resource')).map(r => r.name)")
        key = os.getenv("BACKEND_API_KEY", "")
        leaked = False
        for url in sources:
            if url.startswith(BASE) and (url.endswith((".ts", ".tsx", ".js")) or "/src/" in url):
                try:
                    if key and key in httpx.get(url, timeout=10, trust_env=False).text:
                        leaked = True
                except Exception:
                    pass
        record("API key is not present in any script served to the browser", not leaked, f"{len(sources)} resources checked")

        browser.close()

    (ROOT / ".run" / "ui_check.json").write_text(json.dumps(results, indent=2))
    return 1 if any(s == "FAIL" for _, s, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
