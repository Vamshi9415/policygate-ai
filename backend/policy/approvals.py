# backend/policy/approvals.py
"""
Lifecycle management for human-approval gates.

ApprovalManager turns "a REQUIRE_APPROVAL rule matched" into a concrete,
awaitable ApprovalRequest, and resolves it - by an admin approving,
rejecting, or by its own deadline passing - without anyone polling or
sleeping. It knows nothing about MCP, ToolLoop, Gemini, dashboards,
budgets, rule matching, or constraint evaluation; it only coordinates
ApprovalRequest objects through a PolicyStore. engine.py is the only
caller expected to know this class exists.

Design choices:

  - asyncio.Event, not asyncio.Condition: every waiter on one approval
    is blocked on the exact same one-shot transition (PENDING -> a
    terminal status), which happens at most once per approval. That's
    Event's use case. Condition earns its keep when waiters block on
    *different* predicates over shared state; there's only one predicate
    here, so Condition would add machinery with nothing to spend it on.

  - One Lock + one Event per approval id, not one global pair: keeps
    unrelated approvals from contending with each other at all, and is
    what makes "multiple concurrent approvals" genuinely concurrent
    rather than merely safe.

  - The per-id dict lookups themselves (_get_event, _get_lock) are
    deliberately synchronous and unlocked. dict.setdefault() has no
    `await` inside it, so under asyncio's cooperative scheduling no
    other task can interleave between the lookup and the insert - the
    same reasoning that justified store.py's lock-free reads. The
    per-id Lock exists for a different reason: the *resolution*
    critical section spans real awaits to the store (read status, then
    write status), and that's where two callers really could race.

  - expires_at is never recomputed here. It was set once, at creation,
    in submit_request (from a timeout the *caller* supplies). 
    wait_for_resolution only ever reads it.

Independence note, consistent with the rest of backend/policy/*: this
file imports from .models and .store (sibling modules in this package)
and nothing from backend.agent, backend.llm, or backend.mcp.

Multi-process behaviour and cleanup:
  - The store is the source of truth. The in-process asyncio.Event is only
    a fast path: wait_for_resolution() also re-reads the store every
    poll_interval seconds, so an approval resolved by a *different* worker
    process (or a different ApprovalManager instance) is still noticed
    promptly instead of the waiter hanging until the approval times out.
  - Resolution is an atomic compare-and-set in the store
    (transition_approval: only a PENDING approval can be resolved), so two
    workers racing to approve/reject/time-out the same request cannot both
    win, and a late timeout can never overwrite a human decision.
  - Per-id Lock/Event entries are removed once an approval is terminal and
    has no remaining waiters, so the registries no longer grow without bound.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from typing import Any

from .models import ApprovalRequest, ApprovalStatus, _utcnow
from .store import PolicyStore

ORPHANED_APPROVAL_REASON = (
    "approval window expired with no active waiter (e.g. the server restarted)"
)


class ApprovalManager:
    """Coordinates ApprovalRequest lifecycle through an injected
    PolicyStore. Holds no rule, budget, or tool-execution knowledge -
    only what's needed to create, wait on, and resolve approvals.
    """

    def __init__(
        self,
        store: PolicyStore,
        poll_interval: float = 2.0,
        orphan_grace_seconds: float | None = None,
    ):
        self.store = store
        self.poll_interval = max(0.05, poll_interval)
        # A live waiter notices its own deadline within one poll_interval.
        # expire_overdue() waits this much longer before calling an approval
        # orphaned, so it never races a healthy waiter (and never mislabels
        # an ordinary timeout as "server restarted").
        self.orphan_grace_seconds = (
            2 * self.poll_interval if orphan_grace_seconds is None else max(0.0, orphan_grace_seconds)
        )

        self._events: dict[str, asyncio.Event] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._waiters: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Creation
    # ------------------------------------------------------------------

    async def submit_request(
        self,
        *,
        conversation_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        matched_rule_id: str,
        timeout_seconds: int,
    ) -> ApprovalRequest:
        """Creates and persists a new pending ApprovalRequest."""
        now = _utcnow()
        request = ApprovalRequest(
            conversation_id=conversation_id,
            tool_name=tool_name,
            arguments=arguments,
            matched_rule_id=matched_rule_id,
            expires_at=now + timedelta(seconds=timeout_seconds),
            created_at=now,
        )
        return await self.store.create_approval(request)

    async def find_matching_approval(
        self,
        *,
        conversation_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        matched_rule_id: str,
    ) -> ApprovalRequest | None:
        """Returns the newest approval for the same conversation/tool pair.

        This lets the policy engine reuse an existing approval gate instead of
        creating a new one when the model retries the same tool call.
        """
        approvals = await self.store.list_approvals()

        for approval in reversed(approvals):
            if (
                approval.conversation_id == conversation_id
                and approval.tool_name == tool_name
                and approval.matched_rule_id == matched_rule_id
                and approval.arguments == arguments
            ):
                return approval

        return None

    # ------------------------------------------------------------------
    # Waiting
    # ------------------------------------------------------------------

    async def wait_for_resolution(self, approval_id: str) -> ApprovalRequest:
        """Blocks (without polling) until approval_id reaches APPROVED,
        REJECTED, or TIMED_OUT, then returns the final record."""
        current = await self.store.get_approval(approval_id)
        if current.status is not ApprovalStatus.PENDING:
            return current

        remaining_seconds = (current.expires_at - _utcnow()).total_seconds()

        if remaining_seconds <= 0:
            return await self._resolve(
                approval_id,
                ApprovalStatus.TIMED_OUT,
                resolved_by=None,
                reason="approval window expired before any response",
            )

        event = self._get_event(approval_id)
        self._waiters[approval_id] = self._waiters.get(approval_id, 0) + 1

        try:
            while True:
                remaining_seconds = (current.expires_at - _utcnow()).total_seconds()
                if remaining_seconds <= 0:
                    return await self._resolve(
                        approval_id,
                        ApprovalStatus.TIMED_OUT,
                        resolved_by=None,
                        reason="approval window expired before any response",
                    )

                try:
                    await asyncio.wait_for(
                        event.wait(), timeout=min(remaining_seconds, self.poll_interval)
                    )
                except asyncio.TimeoutError:
                    pass

                # Whether woken by the in-process event or by the poll tick,
                # the store decides: it may have been resolved by another
                # worker process that this event never hears from.
                current = await self.store.get_approval(approval_id)
                if current.status is not ApprovalStatus.PENDING:
                    return current
                event.clear()
        finally:
            left = self._waiters.get(approval_id, 1) - 1
            if left <= 0:
                self._waiters.pop(approval_id, None)
                self._events.pop(approval_id, None)
                self._locks.pop(approval_id, None)
            else:
                self._waiters[approval_id] = left

    async def consume(self, approval_id: str) -> bool:
        """Use up an APPROVED approval (single use).  True if this caller won."""
        consume = getattr(self.store, "consume_approval", None)
        if consume is None:
            # Fail closed: a store that cannot enforce single use must not
            # let an approval authorise unlimited executions.
            return False
        return await consume(approval_id)

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    async def expire_overdue(self) -> int:
        """Time out every PENDING approval whose deadline has passed.

        Normally the waiter inside wait_for_resolution() does this when its
        deadline fires.  But that waiter lives inside an HTTP request: if the
        process restarts or crashes mid-wait, nobody is left to time the
        approval out, and it stays PENDING in the store (and on the
        dashboard) forever.  This sweep closes that gap; it is safe to run
        from any number of workers because _resolve() is first-write-wins.
        See docs/FIXES_NOTES.md (Fix 5).

        Returns how many approvals this call actually transitioned.
        """
        cutoff = _utcnow() - timedelta(seconds=self.orphan_grace_seconds)
        expired = 0
        for approval in await self.store.list_pending_approvals():
            if approval.expires_at > cutoff:
                continue   # not overdue, or overdue so recently a live waiter may still act
            resolved = await self._resolve(
                approval.id,
                ApprovalStatus.TIMED_OUT,
                resolved_by=None,
                reason=ORPHANED_APPROVAL_REASON,
            )
            # Count only transitions this sweep won (first resolution wins:
            # a human or a live waiter may have resolved it concurrently).
            if resolved.resolution_reason == ORPHANED_APPROVAL_REASON:
                expired += 1
        return expired

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    async def approve(
        self,
        approval_id: str,
        *,
        resolved_by: str | None = None,
        reason: str | None = None,
    ) -> ApprovalRequest:
        return await self._resolve(
            approval_id, ApprovalStatus.APPROVED, resolved_by=resolved_by, reason=reason
        )

    async def reject(
        self,
        approval_id: str,
        *,
        resolved_by: str | None = None,
        reason: str | None = None,
    ) -> ApprovalRequest:
        return await self._resolve(
            approval_id, ApprovalStatus.REJECTED, resolved_by=resolved_by, reason=reason
        )

    async def _resolve(
        self,
        approval_id: str,
        status: ApprovalStatus,
        *,
        resolved_by: str | None,
        reason: str | None,
    ) -> ApprovalRequest:
        """Shared transition path. First resolution wins."""
        lock = self._get_lock(approval_id)

        try:
            async with lock:
                current = await self.store.get_approval(approval_id)

                if current.status is not ApprovalStatus.PENDING:
                    return current

                updated = replace(
                    current,
                    status=status,
                    resolved_at=_utcnow(),
                    resolved_by=resolved_by,
                    resolution_reason=reason,
                )
                transition = getattr(self.store, "transition_approval", None)
                if transition is not None:
                    # Atomic compare-and-set: succeeds only while still PENDING,
                    # so the first resolution wins even across processes.
                    stored = await transition(updated)
                else:
                    stored = await self.store.update_approval(updated)
        finally:
            if approval_id not in self._waiters:
                self._locks.pop(approval_id, None)

        # Wake in-process waiters, if any (never creates a registry entry).
        event = self._events.get(approval_id)
        if event is not None:
            event.set()
        return stored

    # ------------------------------------------------------------------
    # Per-id primitive registries
    # ------------------------------------------------------------------

    def _get_event(self, approval_id: str) -> asyncio.Event:
        return self._events.setdefault(approval_id, asyncio.Event())

    def _get_lock(self, approval_id: str) -> asyncio.Lock:
        return self._locks.setdefault(approval_id, asyncio.Lock())