# backend/policy/approval_sweeper.py
"""
Background task that keeps approval state honest across restarts.

An approval's timeout is normally enforced by the request that is waiting
on it (ApprovalManager.wait_for_resolution).  If that request dies (server
restart, crash, client disconnect that kills the worker), the approval would
otherwise stay PENDING forever.  ApprovalSweeper periodically asks the
ApprovalManager to time out anything past its deadline.

Single responsibility: scheduling.  *What* "expire" means lives in
ApprovalManager.expire_overdue(); this class only decides *when* to call it,
and makes sure one failed sweep never kills the loop.
See docs/FIXES_NOTES.md (Fix 5).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class SupportsExpireOverdue(Protocol):
    async def expire_overdue(self) -> int: ...


class ApprovalSweeper:

    def __init__(self, approvals: SupportsExpireOverdue, interval_seconds: float):
        self._approvals = approvals
        self._interval = interval_seconds
        self._task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def sweep_once(self) -> int:
        """One sweep; never raises (a store hiccup must not stop the loop)."""
        try:
            expired = await self._approvals.expire_overdue()
        except Exception:
            logger.warning("Approval sweep failed; will retry next interval.", exc_info=True)
            return 0
        if expired:
            logger.info("Timed out %d stale pending approval(s).", expired)
        return expired

    async def start(self) -> None:
        """Run one sweep now (clears leftovers from a previous process), then
        keep sweeping in the background.  An interval <= 0 disables the
        background loop but still performs the startup sweep."""
        await self.sweep_once()
        if self._interval > 0 and not self.running:
            self._task = asyncio.create_task(self._run(), name="approval-sweeper")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self.sweep_once()
