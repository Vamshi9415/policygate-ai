"""Default policy rules for the DocRAG tool provider.

The rule evaluator's baseline is *default allow* when no rule matches.  That
is a reasonable backdrop for the original CRUD demo tools, but the document
tools include operations that should not be implicitly permitted, so explicit
rules are seeded for them at startup.

Seeding is idempotent and non-destructive: each rule has a fixed id and is
created only if no rule with that id exists.  An administrator who edits or
disables a seeded rule keeps their version.  (To retire one permanently,
disable it rather than deleting it — a deleted seed rule is re-created on the
next start.  Set ``SEED_DEFAULT_POLICIES=false`` to turn seeding off.)
"""

from __future__ import annotations

import logging

from .models import (
    ArgumentConstraint,
    ConstraintType,
    PolicyRule,
    RuleAction,
    RuleType,
)
from .store import PolicyStore

logger = logging.getLogger(__name__)


def default_docrag_rules() -> list[PolicyRule]:
    return [
        # Baseline: read-only document tools are explicitly allowed, with a
        # bound on how many passages one retrieval can pull into the context.
        PolicyRule(
            id="seed-docrag-allow-read",
            name="DocRAG: allow document reading tools",
            action=RuleAction.ALLOW,
            tool_pattern="docrag.*",
            rule_type=RuleType.GLOB,
            priority=10,
            description=(
                "Explicitly allows DocRAG's read-only tools (list, ingest, retrieve, "
                "process, chunk, extract, health). Higher-priority rules below "
                "restrict the sensitive ones."
            ),
            constraints=[
                ArgumentConstraint(
                    field="top_k",
                    constraint_type=ConstraintType.NUMERIC_RANGE,
                    value=[1, 10],
                    allow_rewrite=True,
                    description="Clamp retrieval size to at most 10 passages.",
                ),
                ArgumentConstraint(
                    field="query",
                    constraint_type=ConstraintType.MAX_LENGTH,
                    value=2000,
                    allow_rewrite=True,
                    description="Truncate over-long retrieval queries.",
                ),
            ],
        ),
        # Executes model-written pandas code (sandboxed, but still code
        # execution) against a user's spreadsheet: a human approves each call.
        PolicyRule(
            id="seed-docrag-approve-spreadsheet-code",
            name="DocRAG: approve spreadsheet code execution",
            action=RuleAction.REQUIRE_APPROVAL,
            tool_pattern="docrag.query_spreadsheet",
            rule_type=RuleType.EXACT,
            priority=100,
            approval_timeout_seconds=300,
            reason="Running generated code against a spreadsheet requires human approval.",
            description=(
                "query_spreadsheet executes LLM-generated pandas code. Requires "
                "approval; code longer than 2000 characters is blocked outright."
            ),
            constraints=[
                ArgumentConstraint(
                    field="pandas_code",
                    constraint_type=ConstraintType.MAX_LENGTH,
                    value=2000,
                    description="Reject oversized code blocks.",
                ),
            ],
        ),
        # manage_cache(action="clear") wipes every tenant's vector indexes.
        # Only the read-only "stats" action is permitted for the agent.
        PolicyRule(
            id="seed-docrag-cache-stats-only",
            name="DocRAG: cache statistics only",
            action=RuleAction.ALLOW,
            tool_pattern="docrag.manage_cache",
            rule_type=RuleType.EXACT,
            priority=100,
            description=(
                "Allows manage_cache only with action='stats'. Clearing the cache "
                "drops all tenants' indexes and is an operator action."
            ),
            constraints=[
                ArgumentConstraint(
                    field="action",
                    constraint_type=ConstraintType.ALLOWED_VALUES,
                    value=["stats"],
                    description="Only the read-only 'stats' action is allowed.",
                ),
            ],
        ),
    ]


async def seed_default_rules(store: PolicyStore) -> int:
    """Create any missing default rules.  Returns how many were created."""
    existing = {rule.id for rule in await store.list_rules()}
    created = 0
    for rule in default_docrag_rules():
        if rule.id in existing:
            continue
        await store.create_rule(rule)
        created += 1
        logger.info("Seeded default policy rule: %s", rule.name)
    return created
