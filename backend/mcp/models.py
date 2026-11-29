from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RegisteredTool:
    """One tool discovered from a connected MCP server.

    name
        The name the LLM sees, policy rules match against, and audit logs
        record.  Unique across all providers.  For legacy providers this is
        the bare tool name (``delete_record``); for namespaced providers and
        for any name that would otherwise collide it is the server-qualified
        form (``docrag.retrieve_chunks``).
    remote_name
        The tool's own name on its MCP server — what is actually sent in the
        ``tools/call`` request.
    qualified_name
        Always ``<server_name>.<remote_name>``; accepted as an alias.
    input_schema
        The JSON schema shown to the LLM, with server-controlled parameters
        (see ``trusted_params``) removed.
    trusted_params
        Parameters the server declares that are filled in by the backend from
        the authenticated request context, never by the model.
    read_only
        True when the tool only reads.  Taken from the server's MCP
        ``readOnlyHint`` annotation when present, else inferred from the name
        (see ToolRegistry._infer_read_only).  The tool loop runs read-only
        calls concurrently and side-effecting calls one at a time.
    """

    name: str
    description: str | None
    input_schema: dict[str, Any]
    server_name: str
    remote_name: str = ""
    qualified_name: str = ""
    trusted_params: frozenset[str] = field(default_factory=frozenset)
    read_only: bool = False

    def __post_init__(self) -> None:
        if not self.remote_name:
            self.remote_name = self.name
        if not self.qualified_name:
            self.qualified_name = f"{self.server_name}.{self.remote_name}"
