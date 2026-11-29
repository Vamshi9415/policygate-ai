"""Query tools — document ingestion, processing, chunking, and retrieval.

Every tool is wrapped with ``@guarded()`` which provides rate limiting,
timeout enforcement, structured logging, and error handling.  Transport-level
authentication (bearer token) is enforced by the ASGI layer in
``mcp_server.middleware.http``.

Documents are addressed by **document ID** (``doc_…``), the identifier
returned when a file is uploaded.  The ``tenant_id`` parameter present on
every document tool is supplied by the trusted calling application (the
Guarded AI Agent backend injects it server-side and hides it from the LLM);
it scopes every lookup so one tenant can never read another tenant's
documents.

NOTE: This server is a pure deterministic tool bridge.  It does NOT
contain any LLM, agent, or reasoning logic.
"""

from __future__ import annotations

import ast
import asyncio
import io
import re
from typing import Any

from mcp_server.server import mcp
from mcp_server.middleware import guarded
from mcp_server.middleware.guards import validate_text

from mcp_server.services import documents as doc_store
from mcp_server.services.language import get_language_name
from mcp_server.services.chunking import AdaptiveChunkingStrategy
from mcp_server.services.resolver import (
    get_or_build_retriever,
    ingest,
    load_processed,
    resolve,
)
from mcp_server.core.concurrency import run_in_gpu_pool
from mcp_server.core.logging import get_logger

_logger = get_logger("rag_pipeline")


def _sanitize(text: str) -> str:
    """Remove null bytes and control characters that break JSON serialization."""
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text


# ───────────────────────────────────────────────────────────────────
# Tool — Ingest (extract → chunk → embed → index) an uploaded document
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=600)
async def ingest_document(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Prepare an uploaded document for question answering: extract its text,
    split it into chunks, embed them, and build a persistent vector index.

    Safe to call repeatedly — an already-indexed document returns immediately.
    Uploaded documents are normally ingested automatically, so this only needs
    to be called to re-index a document.

    Args:
        document_id: The document ID (doc_…) returned when the file was uploaded.

    Returns:
        Dict with 'status' ('ready' or 'failed'), 'chunk_count',
        'content_length', 'document_type', and 'detected_language'.
    """
    ref, data = await resolve(document_id, tenant_id)
    return await ingest(ref, data)


# ───────────────────────────────────────────────────────────────────
# Tool — List the caller's uploaded documents
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=30)
async def list_documents(tenant_id: str = "default") -> dict[str, Any]:
    """
    List the documents the user has uploaded, with their document IDs.

    Use this to find the document ID for a file the user refers to by name
    (for example "the report I uploaded") before calling a retrieval or
    extraction tool.

    Returns:
        Dict with 'documents' (list of {document_id, filename, document_type,
        status, chunk_count, size_bytes, created_at}) and 'count'.
    """
    docs = doc_store.list_documents(doc_store.validate_tenant(tenant_id))
    return {
        "documents": [
            {
                "document_id": d.document_id,
                "filename": d.filename,
                "document_type": d.doc_type,
                "status": d.status,
                "chunk_count": d.chunk_count,
                "size_bytes": d.size_bytes,
                "created_at": d.created_at,
            }
            for d in docs
        ],
        "count": len(docs),
    }


# ───────────────────────────────────────────────────────────────────
# Tool — Process / extract document content
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=300)
async def process_document(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract the full textual content and metadata of an uploaded document
    (PDF, DOCX, PPTX, XLSX, CSV, TXT, HTML, or image).  No question answering
    is performed — use this to read or summarise a whole document.  For a
    specific question about a long document prefer 'retrieve_chunks'.

    Args:
        document_id: The document ID (doc_…) returned when the file was uploaded.

    Returns:
        Dict with 'content' (first 50 000 chars), 'content_length',
        'metadata', 'tables', 'images', 'urls', and 'detected_language'.
    """
    ref, data = await resolve(document_id, tenant_id)
    processed = await load_processed(ref, data)

    return {
        "document_id": ref.document_id,
        "content": _sanitize(processed.content[:50_000]),
        "content_length": len(processed.content),
        "metadata": {**processed.metadata, "source": ref.source},
        "tables": [
            {"content": t.content[:5000], "type": t.table_type, "location": t.location}
            for t in processed.tables
        ],
        "images": [
            {"ocr_text": img.ocr_text, "confidence": img.confidence}
            for img in processed.images
        ],
        "urls": [
            {"url": u.url, "type": u.url_type, "context": u.context[:200]}
            for u in processed.extracted_urls
        ],
        "detected_language": processed.detected_language,
        "detected_language_name": get_language_name(processed.detected_language),
    }


# ───────────────────────────────────────────────────────────────────
# Tool — Chunk a document for RAG
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=300)
async def chunk_document(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Split an uploaded document into scored chunks suitable for RAG retrieval
    and return every chunk with its metadata (index, importance score,
    content type).

    Args:
        document_id: The document ID (doc_…) returned when the file was uploaded.

    Returns:
        Dict with 'chunks' list, 'chunk_count', and 'document_type'.
    """
    ref, data = await resolve(document_id, tenant_id)
    processed = await load_processed(ref, data)

    if not processed.content.strip():
        return {"chunks": [], "chunk_count": 0, "document_type": ref.doc_type}

    # CPU-bound tokenizer work: keep it off the event loop.
    chunks = await asyncio.get_running_loop().run_in_executor(
        None, AdaptiveChunkingStrategy.create_chunks, processed.content, ref.doc_type
    )

    return {
        "document_id": ref.document_id,
        "chunks": [
            {
                "text": _sanitize(c.page_content[:5000]),
                "chunk_index": c.metadata.get("chunk_index"),
                "total_chunks": c.metadata.get("total_chunks"),
                "importance_score": c.metadata.get("importance_score"),
                "content_type": c.metadata.get("content_type"),
            }
            for c in chunks
        ],
        "chunk_count": len(chunks),
        "document_type": ref.doc_type,
    }


# ───────────────────────────────────────────────────────────────────
# Tool — Retrieve relevant chunks (vector search, no LLM)
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=300)
async def retrieve_chunks(
    document_id: str, query: str, top_k: int = 5, tenant_id: str = "default"
) -> dict[str, Any]:
    """
    Search an uploaded document for the passages most relevant to a question
    and return the top-K chunks (FAISS vector search + cross-encoder
    reranking).  This is the primary tool for answering a question about the
    contents of a document: call it, then answer from the returned text.

    Args:
        document_id: The document ID (doc_…) returned when the file was uploaded.
        query: The question or search phrase to find relevant passages for.
        top_k: Number of passages to return (default 5, max 20).

    Returns:
        Dict with 'results' (list of {text, chunk_index, page, citation,
        importance_score, content_type}) and 'total_chunks_indexed'.
        'results' is empty when the document contains no extractable text.
        Cite passages to the user with their 'citation' (filename and page).
    """
    validate_text(query, "query")
    if not query.strip():
        return {"error": "query must not be empty", "code": "VALIDATION_ERROR"}
    top_k = max(1, min(int(top_k), 20))

    ref, data = await resolve(document_id, tenant_id)
    processed = await load_processed(ref, data)

    if not processed.content.strip():
        return {"document_id": ref.document_id, "results": [], "total_chunks_indexed": 0}

    retriever, total_chunks, source = await get_or_build_retriever(ref, processed)
    if retriever is None:
        return {"document_id": ref.document_id, "results": [], "total_chunks_indexed": 0}

    _logger.info(
        "rag.retrieve",
        extra={"tool": "retrieve_chunks",
               "detail": f"key={ref.key} index={source} top_k={top_k} query_len={len(query)}"},
    )
    results = await run_in_gpu_pool(retriever.retrieve, query, top_k)

    return {
        "document_id": ref.document_id,
        "filename": ref.source,
        "results": [_result_entry(r, ref.source) for r in results],
        "total_chunks_indexed": total_chunks,
    }


def _citation(filename: str | None, page: int | None, page_end: int | None = None) -> str:
    name = filename or "document"
    if not page:
        return name
    if page_end and page_end != page:
        return f"{name}, pp. {page}-{page_end}"
    return f"{name}, p. {page}"


def _result_entry(doc, filename: str | None, document_id: str | None = None) -> dict[str, Any]:
    """One retrieved passage, with a ready-to-use citation (Batch D)."""
    page = doc.metadata.get("page")
    page_end = doc.metadata.get("page_end") or page
    entry = {
        "text": _sanitize(doc.page_content),
        "chunk_index": doc.metadata.get("chunk_index"),
        "page": page,
        "page_end": page_end,
        "citation": _citation(filename, page, page_end),
        "importance_score": doc.metadata.get("importance_score"),
        "content_type": doc.metadata.get("content_type"),
    }
    if document_id is not None:
        entry["document_id"] = document_id
    if "rerank_score" in doc.metadata:
        entry["relevance"] = doc.metadata["rerank_score"]
    return entry


# ───────────────────────────────────────────────────────────────────
# Tool — Search across all of the user's documents
# ───────────────────────────────────────────────────────────────────

# Bound the work one search can trigger: each document may need extracting
# and indexing the first time it is searched.
MAX_DOCUMENTS_PER_SEARCH = 20


@mcp.tool()
@guarded(timeout=600)
async def search_documents(
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
    tenant_id: str = "default",
) -> dict[str, Any]:
    """
    Search ALL of the user's uploaded documents (or the given subset) for the
    passages most relevant to a question.  Use this when the user does not
    name a specific document, or asks to compare or combine information
    across documents.  Each result says which document and page it came from;
    cite those to the user.

    Args:
        query: The question or search phrase.
        top_k: Number of passages to return overall (default 5, max 20).
        document_ids: Optional list of document IDs to restrict the search to.

    Returns:
        Dict with 'results' (list of {document_id, filename, text, page,
        citation, relevance, ...}, best first), 'documents_searched' and
        'documents_skipped' (with reasons).
    """
    validate_text(query, "query")
    if not query.strip():
        return {"error": "query must not be empty", "code": "VALIDATION_ERROR"}
    top_k = max(1, min(int(top_k), 20))
    tenant = doc_store.validate_tenant(tenant_id)

    if document_ids:
        targets = list(dict.fromkeys(document_ids))
    else:
        targets = [d.document_id for d in doc_store.list_documents(tenant)]
    skipped: list[dict[str, str]] = []
    not_searched = 0
    if len(targets) > MAX_DOCUMENTS_PER_SEARCH:
        not_searched = len(targets) - MAX_DOCUMENTS_PER_SEARCH
        targets = targets[:MAX_DOCUMENTS_PER_SEARCH]

    # 1. Candidates from every document (hybrid search, no reranking yet).
    candidates: list[tuple[Any, str, str | None]] = []   # (doc, document_id, filename)
    searched = 0
    for document_id in targets:
        try:
            ref, data = await resolve(document_id, tenant)
            processed = await load_processed(ref, data)
            if not processed.content.strip():
                skipped.append({"document_id": document_id, "reason": "no extractable text"})
                continue
            retriever, _, _ = await get_or_build_retriever(ref, processed)
            if retriever is None:
                skipped.append({"document_id": document_id, "reason": "no text to index"})
                continue
            hits = await run_in_gpu_pool(
                lambda r=retriever: r.retrieve(query, top_k=top_k, use_reranking=False)
            )
            candidates += [(h, ref.document_id, ref.source) for h in hits]
            searched += 1
        except Exception as exc:   # one bad document must not sink the search
            skipped.append({"document_id": document_id, "reason": type(exc).__name__})

    # 2. One cross-encoder pass over the merged pool: its scores are
    #    comparable across documents (same query), unlike vector distances
    #    from different indexes.
    ranked = await run_in_gpu_pool(_rerank_across, query, candidates)

    _logger.info("rag.search_documents",
                 extra={"tool": "search_documents",
                        "detail": f"docs={searched} candidates={len(candidates)} top_k={top_k}"})
    return {
        "results": [_result_entry(doc, filename, document_id) | {"filename": filename}
                    for doc, document_id, filename in ranked[:top_k]],
        "documents_searched": searched,
        "documents_skipped": skipped,
        # Over the per-call limit: a count, not an echo of model-supplied IDs.
        "documents_over_limit": not_searched,
    }


def _rerank_across(query: str, candidates: list) -> list:
    """Order (doc, document_id, filename) tuples by cross-encoder relevance;
    keep the incoming order if the reranker is unavailable."""
    from mcp_server.core.config import RERANK_AVAILABLE
    from mcp_server.core.models import get_reranker

    if not candidates or not RERANK_AVAILABLE:
        return candidates
    try:
        reranker = get_reranker()
        if reranker is None:
            return candidates
        scores = reranker.predict([[query, doc.page_content] for doc, _, _ in candidates])
    except Exception as exc:
        _logger.warning("search_documents.rerank_failed", extra={"error_detail": str(exc)})
        return candidates
    from mcp_server.services.retrieval import _with_metadata
    scored = [((_with_metadata(doc, rerank_score=round(float(score), 4)), did, name), score)
              for (doc, did, name), score in zip(candidates, scores)]
    return [c for c, _ in sorted(scored, key=lambda pair: pair[1], reverse=True)]


# ───────────────────────────────────────────────────────────────────
# Tool — Sandboxed pandas code execution for spreadsheets (XLSX/CSV)
# ───────────────────────────────────────────────────────────────────

# Functions blocked in user-submitted pandas code.
_BLOCKED_CALLS = frozenset({
    'exec', 'eval', 'compile', '__import__', 'open',
    'getattr', 'setattr', 'delattr', 'breakpoint', 'input',
    'exit', 'quit', 'globals', 'locals', 'vars', 'dir',
    'memoryview', 'classmethod', 'staticmethod',
    'property', 'super', 'object', 'type',
})

# ``to_*`` attributes that only convert in memory and are therefore safe.
_SAFE_TO_ATTRS = frozenset({
    'to_string', 'to_dict', 'to_list', 'tolist', 'to_numpy', 'to_frame',
    'to_series', 'to_datetime', 'to_numeric', 'to_timedelta', 'to_period',
    'to_timestamp', 'to_flat_index', 'to_records', 'to_pydatetime',
    'to_pytimedelta', 'to_julian_date', 'to_offset',
})

# Attribute names that reach the filesystem, the network, pickle, or an
# expression evaluator.  ``pd`` and ``np`` are exposed to the code, so every
# I/O entry point on them (pd.read_csv, pd.read_pickle, np.load, df.to_csv …)
# must be unreachable — attribute *access* is blocked, not just calls.
_BLOCKED_ATTRS = frozenset({
    'eval', 'load', 'loads', 'loadtxt', 'genfromtxt', 'fromfile', 'tofile',
    'save', 'savez', 'savez_compressed', 'savetxt', 'memmap', 'dump', 'dumps',
    'io', 'os', 'sys', 'subprocess', 'pickle', 'ctypeslib', 'ctypes',
    'distutils', 'f2py', 'testing', 'compat', 'util', 'core', 'lib', 'api',
    'ExcelFile', 'ExcelWriter', 'HDFStore', 'DataSource', 'pipe', 'style',
    'plot', 'hist', 'boxplot',
})


def _validate_pandas_code(code: str) -> str | None:
    """Return an error string if *code* is unsafe, else ``None``."""
    if not code or not code.strip():
        return "No pandas code provided."
    if len(code) > 2000:
        return "Code exceeds 2 000-character limit."

    try:
        try:
            tree = ast.parse(code, mode='eval')
        except SyntaxError:
            tree = ast.parse(code, mode='exec')
    except SyntaxError as e:
        return f"Syntax error: {e}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "Import statements are not allowed."
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                return "Function and class definitions are not allowed."
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _BLOCKED_CALLS:
                return f"Function '{func.id}()' is not allowed."
        if isinstance(node, ast.Name) and node.id in _BLOCKED_CALLS:
            return f"Name '{node.id}' is not allowed."
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith('_'):
                return f"Private/dunder attribute '.{attr}' access is not allowed."
            if attr.startswith('read_'):
                return f"Attribute '.{attr}' is not allowed (file/network I/O)."
            if attr.startswith('to_') and attr not in _SAFE_TO_ATTRS:
                return f"Attribute '.{attr}' is not allowed (file/network I/O)."
            if attr in _BLOCKED_ATTRS:
                return f"Attribute '.{attr}' is not allowed."

    return None


def _load_dataframes(
    file_content: bytes, file_type: str, sheet_name: str = "",
) -> tuple:
    """Load file into DataFrames.  Returns ``(default_df, sheets_dict, col_info)``."""
    import pandas as pd

    sheets: dict[str, pd.DataFrame] = {}

    if file_type == "csv":
        df = pd.read_csv(io.BytesIO(file_content))
        sheets["CSV"] = df
    else:
        xls = pd.ExcelFile(io.BytesIO(file_content), engine="openpyxl")
        target = sheet_name if sheet_name and sheet_name in xls.sheet_names else None
        for name in (xls.sheet_names if target is None else [target]):
            sheets[name] = xls.parse(name)
        df = sheets[next(iter(sheets))]

    col_info = {
        str(col): {
            "dtype": str(df[col].dtype),
            "non_null": int(df[col].count()),
            "sample_values": [str(v) for v in df[col].dropna().head(3).tolist()],
        }
        for col in df.columns
    }
    return df, sheets, col_info


def _exec_pandas_code(df, sheets: dict, code: str) -> str:
    """Execute *code* in a sandboxed namespace and serialise the result."""
    import pandas as pd
    import numpy as np

    safe_builtins = {
        'len': len, 'str': str, 'int': int, 'float': float,
        'list': list, 'dict': dict, 'tuple': tuple, 'set': set,
        'min': min, 'max': max, 'sum': sum, 'round': round,
        'sorted': sorted, 'enumerate': enumerate, 'range': range,
        'zip': zip, 'map': map, 'filter': filter,
        'bool': bool, 'abs': abs, 'any': any, 'all': all,
        'isinstance': isinstance, 'print': lambda *a, **kw: None,
        'True': True, 'False': False, 'None': None,
        'ValueError': ValueError, 'TypeError': TypeError,
        'KeyError': KeyError, 'IndexError': IndexError,
    }

    namespace: dict[str, Any] = {
        '__builtins__': safe_builtins,
        'pd': pd,
        'np': np,
        'df': df,
        'sheets': sheets,
    }

    # Single expression → eval(); multi-line → exec() expecting `result`.
    try:
        tree = ast.parse(code, mode='eval')
        result = eval(compile(tree, '<query>', 'eval'), namespace)  # noqa: S307
    except SyntaxError:
        exec(compile(code, '<query>', 'exec'), namespace)  # noqa: S102
        if 'result' not in namespace:
            return (
                "Error: multi-line code must assign the final answer "
                "to a variable named `result`."
            )
        result = namespace['result']

    # Serialise to string
    if isinstance(result, pd.DataFrame):
        if len(result) > 50:
            return f"{result.head(50).to_string()}\n... [{len(result)} total rows]"
        return result.to_string()
    if isinstance(result, pd.Series):
        if len(result) > 50:
            return f"{result.head(50).to_string()}\n... [{len(result)} total items]"
        return result.to_string()
    if isinstance(result, np.generic):
        return str(result.item())
    return str(result)


@mcp.tool()
@guarded(timeout=120)
async def query_spreadsheet(
    document_id: str,
    pandas_code: str,
    sheet_name: str = "",
    tenant_id: str = "default",
) -> dict[str, Any]:
    """
    Execute pandas code against an uploaded XLSX or CSV file for precise
    lookups, filters, and aggregations.

    The loaded DataFrame is available as ``df``.  For multi-sheet XLSX
    files a ``sheets`` dict (sheet_name -> DataFrame) is also available.
    ``pd`` (pandas) and ``np`` (numpy) are provided.  File and network I/O
    (pd.read_*, .to_csv, np.load, …), imports, and private attributes are
    blocked.  If you do not know the column names, call 'extract_xlsx_tables'
    or 'extract_csv_tables' first.

    For single expressions, write them directly::

        df[df['Name'].str.contains('Alice', case=False)]['Phone'].values[0]

    For multi-line logic, assign the final answer to ``result``::

        filtered = df[df['Region'] == 'East']
        result = filtered['Revenue'].sum()

    Args:
        document_id:  The document ID (doc_…) of an uploaded XLSX or CSV file.
        pandas_code:  Pandas expression or code block to execute on ``df``.
        sheet_name:   Target sheet name (XLSX only).  Default: first sheet.

    Returns:
        Dict with 'result', 'columns', 'shape', and 'dtypes' for
        follow-up queries.
    """
    validate_text(pandas_code, "pandas_code")

    ref, doc_content = await resolve(document_id, tenant_id)
    doc_type = ref.doc_type

    if doc_type not in ("xlsx", "csv"):
        return {
            "error": f"query_spreadsheet only supports XLSX/CSV files, got '{doc_type}'.",
            "code": "VALIDATION_ERROR",
        }

    # Validate code safety
    error = _validate_pandas_code(pandas_code)
    if error:
        return {"error": error, "code": "VALIDATION_ERROR"}

    _logger.info("spreadsheet.exec — running pandas code",
                 extra={"tool": "query_spreadsheet",
                        "detail": f"code_length={len(pandas_code)}, doc_type={doc_type}"})

    loop = asyncio.get_running_loop()

    def _run():
        df, sheets_dict, col_info = _load_dataframes(doc_content, doc_type, sheet_name)
        result_str = _exec_pandas_code(df, sheets_dict, pandas_code)
        return result_str, col_info, df.shape, {str(c): str(d) for c, d in df.dtypes.items()}

    result_str, col_info, shape, dtypes = await loop.run_in_executor(None, _run)

    return {
        "document_id": ref.document_id,
        "result": _sanitize(result_str[:10_000]),
        "columns": col_info,
        "shape": list(shape),
        "dtypes": dtypes,
    }
