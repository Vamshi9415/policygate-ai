"""Regression tests for approval reuse in the policy engine."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.policy.approvals import ApprovalManager
from backend.policy.engine import PolicyEngine
from backend.policy.models import DecisionOutcome, PolicyRule, RuleAction, RuleType
from backend.policy.store import InMemoryPolicyStore


def test_same_conversation_reuses_existing_approval() -> None:
    async def scenario() -> None:
        store = InMemoryPolicyStore()
        await store.create_rule(
            PolicyRule(
                name="approve-update-record",
                action=RuleAction.REQUIRE_APPROVAL,
                tool_pattern="update_record",
                rule_type=RuleType.EXACT,
                approval_timeout_seconds=30,
            )
        )

        approvals = ApprovalManager(store)
        engine = PolicyEngine(store, approval_manager=approvals)
        arguments = {"key": "user_1", "role": "Developer"}

        first_task = asyncio.create_task(
            engine.evaluate(
                conversation_id="conv-1",
                tool_name="update_record",
                arguments=arguments,
            )
        )

        pending_id = None
        for _ in range(100):
            pending = await store.list_pending_approvals()
            if pending:
                pending_id = pending[0].id
                break
            await asyncio.sleep(0.01)

        assert pending_id is not None
        await approvals.approve(pending_id, resolved_by="admin", reason="approved once")

        first_decision = await first_task
        assert first_decision.allowed is True
        assert first_decision.outcome is DecisionOutcome.APPROVED

        # Batch C: approvals are single use.  The first call consumed it, so an
        # identical repeat asks for a NEW approval instead of re-running.
        assert (await store.list_approvals())[0].consumed is True
        second_task = asyncio.create_task(engine.evaluate(
            conversation_id="conv-1",
            tool_name="update_record",
            arguments=arguments,
        ))
        second_pending = None
        for _ in range(100):
            pending = await store.list_pending_approvals()
            if pending:
                second_pending = pending[0].id
                break
            await asyncio.sleep(0.01)
        assert second_pending is not None and second_pending != pending_id
        await approvals.reject(second_pending, resolved_by="admin")
        second_decision = await second_task
        assert second_decision.allowed is False
        assert len(await store.list_approvals()) == 2

    asyncio.run(scenario())

# --- Fix 5 (docs/FIXES_NOTES.md): approvals orphaned by a restart -----------

def _submit(approvals: ApprovalManager, timeout_seconds: int):
    return approvals.submit_request(
        conversation_id="conv-x",
        tool_name="update_record",
        arguments={"key": "k"},
        matched_rule_id="rule-1",
        timeout_seconds=timeout_seconds,
    )


def test_expire_overdue_times_out_only_past_deadline() -> None:
    from backend.policy.approvals import ORPHANED_APPROVAL_REASON
    from backend.policy.models import ApprovalStatus

    async def scenario() -> None:
        store = InMemoryPolicyStore()
        approvals = ApprovalManager(store, orphan_grace_seconds=0)
        # Simulates a request whose waiter died: nobody is waiting on it.
        overdue = await _submit(approvals, timeout_seconds=-1)
        fresh = await _submit(approvals, timeout_seconds=300)

        assert await approvals.expire_overdue() == 1
        assert (await store.get_approval(overdue.id)).status is ApprovalStatus.TIMED_OUT
        assert (await store.get_approval(overdue.id)).resolution_reason == ORPHANED_APPROVAL_REASON
        assert (await store.get_approval(fresh.id)).status is ApprovalStatus.PENDING
        # Idempotent: a second sweep (e.g. another worker) changes nothing.
        assert await approvals.expire_overdue() == 0

    asyncio.run(scenario())


def test_expire_overdue_never_overrides_a_human_decision() -> None:
    from backend.policy.models import ApprovalStatus

    async def scenario() -> None:
        store = InMemoryPolicyStore()
        approvals = ApprovalManager(store, orphan_grace_seconds=0)
        request = await _submit(approvals, timeout_seconds=-1)
        await approvals.approve(request.id, resolved_by="admin")
        assert await approvals.expire_overdue() == 0
        assert (await store.get_approval(request.id)).status is ApprovalStatus.APPROVED

    asyncio.run(scenario())


def test_sweeper_starts_with_a_sweep_and_survives_errors() -> None:
    from backend.policy.approval_sweeper import ApprovalSweeper

    class Flaky:
        calls = 0

        async def expire_overdue(self) -> int:
            Flaky.calls += 1
            if Flaky.calls == 2:
                raise RuntimeError("store down")
            return 1

    async def scenario() -> None:
        sweeper = ApprovalSweeper(Flaky(), interval_seconds=0.01)
        await sweeper.start()
        assert Flaky.calls == 1 and sweeper.running
        await asyncio.sleep(0.08)
        assert Flaky.calls >= 3          # kept going after the failing sweep
        await sweeper.stop()
        assert not sweeper.running

    asyncio.run(scenario())


def test_expire_overdue_leaves_just_expired_approvals_to_their_waiter() -> None:
    """Grace period: a live waiter re-checks within poll_interval, so the
    sweeper must not race it (nor mislabel an ordinary timeout as orphaned)."""
    from backend.policy.models import ApprovalStatus

    async def scenario() -> None:
        store = InMemoryPolicyStore()
        approvals = ApprovalManager(store, poll_interval=2.0)   # grace = 4 s
        assert approvals.orphan_grace_seconds == 4.0
        just_expired = await _submit(approvals, timeout_seconds=-1)
        long_expired = await _submit(approvals, timeout_seconds=-60)
        assert await approvals.expire_overdue() == 1
        assert (await store.get_approval(just_expired.id)).status is ApprovalStatus.PENDING
        assert (await store.get_approval(long_expired.id)).status is ApprovalStatus.TIMED_OUT

    asyncio.run(scenario())


def test_mongo_store_methods_are_all_awaitable_and_offloaded() -> None:
    """Validator finding: a method missing @_in_worker_thread would block the loop."""
    import inspect
    from backend.policy import mongo_store
    from backend.policy.store import PolicyStore

    abstract = {name for name, member in vars(PolicyStore).items()
                if inspect.iscoroutinefunction(member)}
    assert abstract, "PolicyStore defines async methods"
    for name in abstract:
        method = getattr(mongo_store.MongoPolicyStore, name)
        assert inspect.iscoroutinefunction(method), name
    offloaded = [n for n in abstract
                 if getattr(getattr(mongo_store.MongoPolicyStore, n), "__wrapped__", None)]
    # enable/disable delegate to the offloaded _set_rule_enabled.
    assert set(abstract) - set(offloaded) <= {"enable_rule", "disable_rule"}


def test_approved_but_unused_approval_is_used_exactly_once() -> None:
    """The resume case: the waiter died before using its approval.  The
    resumed call may use it - once."""
    from backend.policy.models import ApprovalStatus

    async def scenario() -> None:
        store = InMemoryPolicyStore()
        rule = await store.create_rule(PolicyRule(
            name="approve", action=RuleAction.REQUIRE_APPROVAL, tool_pattern="update_record",
            rule_type=RuleType.EXACT, approval_timeout_seconds=1))
        approvals = ApprovalManager(store, poll_interval=0.05)
        engine = PolicyEngine(store, approval_manager=approvals)
        request = await approvals.submit_request(
            conversation_id="c", tool_name="update_record", arguments={"key": "k"},
            matched_rule_id=rule.id, timeout_seconds=60)
        await approvals.approve(request.id, resolved_by="admin")      # nobody waiting

        first = await engine.evaluate(conversation_id="c", tool_name="update_record",
                                      arguments={"key": "k"})
        assert first.allowed and first.outcome is DecisionOutcome.APPROVED
        assert (await store.get_approval(request.id)).consumed

        # A second identical call needs a new approval; with nobody to grant
        # it, it times out instead of re-running the write.
        second = await engine.evaluate(conversation_id="c", tool_name="update_record",
                                       arguments={"key": "k"})
        assert second.allowed is False
        statuses = sorted(a.status.value for a in await store.list_approvals())
        assert statuses == sorted([ApprovalStatus.APPROVED.value, ApprovalStatus.TIMED_OUT.value])

    asyncio.run(scenario())
