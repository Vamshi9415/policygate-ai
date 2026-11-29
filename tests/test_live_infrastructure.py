"""Live checks of external integrations: MongoDB and Gemini.

These verify that the configured credentials actually authenticate — the
presence of an environment variable proves nothing.  Skipped when the
configuration is absent; a present-but-invalid credential FAILS.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import timedelta

import pytest

pytestmark = pytest.mark.live


def _mongo_configured() -> bool:
    return all(os.getenv(n) for n in ("MONGO_USER", "MONGO_PASS", "MONGO_HOST_URI", "MONGO_DB_NAME", "MONGO_APP_NAME"))


@pytest.fixture(scope="module")
def mongo_store():
    if not _mongo_configured():
        pytest.skip("MongoDB is not configured")
    from backend.policy.mongo_store import MongoPolicyStore

    store = MongoPolicyStore(db_name=os.environ["MONGO_DB_NAME"] + "_pytest")
    yield store
    store._client.drop_database(os.environ["MONGO_DB_NAME"] + "_pytest")
    store.close()


class TestMongo:

    def test_connection_and_authentication(self, mongo_store):
        assert mongo_store._client.admin.command("ping")["ok"] == 1.0

    def test_datetimes_round_trip_timezone_aware(self, mongo_store):
        """Regression: naive datetimes from MongoDB broke approval expiry maths."""
        from backend.policy.approvals import ApprovalManager
        from backend.policy.models import ApprovalStatus, _utcnow

        async def scenario():
            mgr = ApprovalManager(mongo_store, poll_interval=0.2)
            req = await mgr.submit_request(conversation_id="pytest", tool_name="t", arguments={"a": 1},
                                           matched_rule_id="r", timeout_seconds=30)
            stored = await mongo_store.get_approval(req.id)
            assert stored.expires_at.tzinfo is not None
            assert timedelta(0) < stored.expires_at - _utcnow() <= timedelta(seconds=30)
            waiter = asyncio.create_task(mgr.wait_for_resolution(req.id))
            await asyncio.sleep(0.3)
            # resolved by a different manager instance, as another worker would
            await ApprovalManager(mongo_store).approve(req.id, resolved_by="pytest")
            return await asyncio.wait_for(waiter, 5)

        assert asyncio.run(scenario()).status is ApprovalStatus.APPROVED

    def test_approval_transition_is_compare_and_set(self, mongo_store):
        from dataclasses import replace

        from backend.policy.approvals import ApprovalManager
        from backend.policy.models import ApprovalStatus

        async def scenario():
            mgr = ApprovalManager(mongo_store)
            req = await mgr.submit_request(conversation_id="pytest", tool_name="t", arguments={},
                                           matched_rule_id="r", timeout_seconds=30)
            await mgr.reject(req.id, resolved_by="first")
            late = await mongo_store.transition_approval(replace(req, status=ApprovalStatus.APPROVED))
            return late.status

        assert asyncio.run(scenario()) is ApprovalStatus.REJECTED

    def test_budget_increment_is_atomic(self, mongo_store):
        cid = f"pytest-{uuid.uuid4().hex[:8]}"

        async def scenario():
            await asyncio.gather(*[
                asyncio.to_thread(asyncio.run, mongo_store.increment_budget_state(cid, 3, 2)) for _ in range(20)
            ])
            return await mongo_store.get_budget_state(cid)

        state = asyncio.run(scenario())
        assert (state.input_tokens, state.output_tokens) == (60, 40)

    def test_connection_failure_is_reported(self, monkeypatch):
        from pymongo.errors import PyMongoError

        from backend.policy.mongo_store import MongoPolicyStore

        monkeypatch.setenv("MONGO_PASS", "definitely-not-the-password")
        with pytest.raises(PyMongoError):
            MongoPolicyStore()

    def test_missing_mongo_variables_are_named(self, monkeypatch):
        from backend.policy.mongo_connection import MongoSettings

        monkeypatch.delenv("MONGO_USER", raising=False)
        with pytest.raises(RuntimeError, match="MONGO_USER"):
            MongoSettings.from_env()


class TestGemini:

    def test_missing_keys_raise_a_clear_error(self, monkeypatch):
        from backend.llm.gemini import GeminiClient

        for name in list(os.environ):
            if name.startswith("GEMINI_API_KEY"):
                monkeypatch.delenv(name)
        with pytest.raises(ValueError, match="No Gemini API keys found"):
            GeminiClient()

    def test_real_key_authenticates_and_generates(self):
        from backend.llm.base import Message
        from backend.llm.gemini import GeminiClient

        if not any(k.startswith("GEMINI_API_KEY") for k in os.environ):
            pytest.skip("Gemini is not configured")

        async def scenario():
            client = GeminiClient()
            try:
                return await client.generate([Message.user("Reply with exactly the word: pong")])
            finally:
                await client.close()

        response = asyncio.run(scenario())
        assert "pong" in (response.content or "").lower()
        assert response.usage.input_tokens > 0

    def test_invalid_key_raises_llm_error(self):
        from backend.llm.base import LLMError, Message
        from backend.llm.gemini import GeminiClient

        async def scenario():
            client = GeminiClient(keys=["AIzaSyInvalidKeyForTesting000000000000000"])
            try:
                await client.generate([Message.user("hi")])
            finally:
                await client.close()

        with pytest.raises(LLMError):
            asyncio.run(scenario())
