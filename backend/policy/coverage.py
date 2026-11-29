# backend/policy/coverage.py
"""
Rule coverage: which tools does a policy rule actually match?

Why: the policy engine is default-allow - a tool no rule matches is
allowed.  So a rule whose pattern matches *nothing* (a typo, or the
qualified name ``local-crud.delete_record`` when the tool is exposed as
``delete_record``) silently has no effect: a BLOCK rule that blocks
nothing fails open.  This was found while building the agent eval
(docs/FIXES_NOTES.md, Batch B2 / Batch C).

This module reports coverage so the admin API and startup logs can warn.
It takes plain tool names (and an alias -> canonical-name map) rather than
the ToolRegistry, so the policy package still imports nothing from mcp/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .models import PolicyRule, RuleType
from .rules import RuleMatcher


@dataclass(frozen=True)
class RuleCoverage:
    matched_tools: list[str] = field(default_factory=list)
    warning: str | None = None


def rule_coverage(
    rule: PolicyRule,
    tool_names: Sequence[str],
    aliases: Mapping[str, str] | None = None,
) -> RuleCoverage:
    """Match *rule* against the canonical *tool_names* the policy engine sees.

    With no known tools (MCP not connected yet), or for a disabled rule,
    nothing is claimed either way: an empty coverage with no warning.
    """
    if not tool_names or not rule.enabled:
        return RuleCoverage()      # nothing known yet, or a disabled rule: no claim
    matcher = RuleMatcher()
    matched = [name for name in tool_names if matcher.match(name, [rule])]
    if matched:
        return RuleCoverage(matched_tools=matched)

    aliases = aliases or {}
    if rule.rule_type is RuleType.EXACT and rule.tool_pattern in aliases:
        canonical = aliases[rule.tool_pattern]
        warning = (
            f"No tool is named '{rule.tool_pattern}'. Rules match a tool's exposed name; "
            f"did you mean '{canonical}'? Until fixed, this rule has no effect."
        )
    else:
        warning = (
            f"This rule matches none of the {len(tool_names)} known tools. The policy engine "
            "allows any tool no rule matches, so this rule currently has no effect."
        )
    return RuleCoverage(warning=warning)
