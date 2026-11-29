# backend/api/routers/approvals.py
"""Approval management routes for the FastAPI admin backend."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from backend.agent.conversation_runner import ConversationRunner
from backend.api.dependencies import (
    get_approval_manager,
    get_conversation_runner,
    get_policy_store,
)
from backend.api.schemas import (
    ApprovalDecision,
    ApprovalResponse,
    to_approval_response,
)
from backend.policy.approvals import ApprovalManager
from backend.policy.store import PolicyStore

router = APIRouter(prefix="/approvals", tags=["Approvals"])
logger = logging.getLogger(__name__)


@router.get("/pending", response_model=list[ApprovalResponse])
async def list_pending_approvals(
    store: PolicyStore = Depends(get_policy_store),
) -> list[ApprovalResponse]:
    """Returns all currently pending approval requests."""
    approvals = await store.list_pending_approvals()
    logger.info("Listed %d pending approval(s)", len(approvals))
    return [to_approval_response(approval) for approval in approvals]


@router.get("", response_model=list[ApprovalResponse])
async def list_all_approvals(
    store: PolicyStore = Depends(get_policy_store),
) -> list[ApprovalResponse]:
    """Returns every approval request, including resolved ones."""
    approvals = await store.list_approvals()
    logger.info("Listed %d approval(s)", len(approvals))
    return [to_approval_response(approval) for approval in approvals]


@router.post("/{approval_id}/approve", response_model=ApprovalResponse)
async def approve_request(
    approval_id: str,
    payload: ApprovalDecision,
    approvals: ApprovalManager = Depends(get_approval_manager),
    runner: ConversationRunner = Depends(get_conversation_runner),
) -> ApprovalResponse:
    """Approves a pending approval request.

    If the chat turn that asked for this approval is no longer running (the
    server restarted while it waited), the turn is resumed in the background
    so its answer is ready when the user returns.  See conversation_runner.py.
    """
    resolved = await approvals.approve(
        approval_id=approval_id,
        resolved_by=payload.resolved_by,   # matched to ApprovalManager.approve() kwarg
        reason=payload.reason,
    )
    runner.resume_in_background(resolved.conversation_id)
    return to_approval_response(resolved)


@router.post("/{approval_id}/reject", response_model=ApprovalResponse)
async def reject_request(
    approval_id: str,
    payload: ApprovalDecision,
    approvals: ApprovalManager = Depends(get_approval_manager),
) -> ApprovalResponse:
    """Rejects a pending approval request."""
    resolved = await approvals.reject(
        approval_id=approval_id,
        resolved_by=payload.resolved_by,   # matched to ApprovalManager.reject() kwarg
        reason=payload.reason,
    )
    return to_approval_response(resolved)
