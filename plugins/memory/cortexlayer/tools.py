"""The library tools the agent can call. Names and behaviour follow CortexLayer's MCP tools."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from cortexlayer import CortexClient
from cortexlayer.errors import ConflictError, InvalidRequestError, NotFoundError

from .directory import LibraryDirectory

_LIBRARY = {"type": "string", "description": "A library's name from library_list, or its id."}
_PATH = {"type": "string", "description": "The file's path in the library, such as work/plan.md."}
_SUMMARY = {"type": "string",
            "description": "One sentence saying what the file covers. Search results show it."}


def _schema(name: str, description: str, properties: Dict[str, Any], *required: str) -> Dict[str, Any]:
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)}}


SCHEMAS: List[Dict[str, Any]] = [
    _schema(
        "library_list",
        "List the user's CortexLayer libraries (folders of notes and documents they also open and "
        "edit themselves), or the files in one. A name like Team/Notes is shared with other people.",
        {"library": _LIBRARY,
         "path_prefix": {"type": "string", "description": "Only files under this folder."}},
    ),
    _schema(
        "library_search",
        "Find where something is in the user's CortexLayer libraries. Returns the library, path, "
        "heading and lines of each match with a short extract: open the file with library_read for "
        "the rest.",
        {"query": {"type": "string"}, "library": _LIBRARY,
         "path_prefix": {"type": "string", "description": "Only this folder or file."},
         "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10}},
        "query",
    ),
    _schema(
        "library_read",
        "Read a text file from a library. Returns its version, which library_write needs.",
        {"library": _LIBRARY, "path": _PATH,
         "lines": {"type": "string", "description": 'Only these lines, such as "40-80".'}},
        "library", "path",
    ),
    _schema(
        "library_write",
        "Create a text file in a library, or replace one you have read by passing its version as "
        "base_version. If someone changed it since, both edits are merged, or yours is kept as a "
        "separate copy. Use library_edit_section to change part of a file. If the library has an "
        "AGENTS.md, read it first and follow its rules. Always give a summary for a markdown file.",
        {"library": _LIBRARY, "path": _PATH, "content": {"type": "string"},
         "base_version": {"type": "integer", "minimum": 1}, "summary": _SUMMARY},
        "library", "path", "content",
    ),
    _schema(
        "library_edit_section",
        "Replace everything under one heading of a markdown file, subsections included.",
        {"library": _LIBRARY, "path": _PATH,
         "heading": {"type": "string", "description": "The heading, without # marks."},
         "body": {"type": "string", "description": "The new text, without the heading."},
         "base_version": {"type": "integer", "minimum": 1}, "summary": _SUMMARY},
        "library", "path", "heading", "body",
    ),
]


def _need(args: Dict[str, Any], *names: str) -> List[Any]:
    missing = [name for name in names if args.get(name) is None]
    if missing:
        raise InvalidRequestError(f"missing: {', '.join(missing)}")
    return [args[name] for name in names]


def _list(client: CortexClient, libraries: LibraryDirectory, args: Dict[str, Any]) -> Dict[str, Any]:
    if not args.get("library"):
        return {"libraries": [{"id": i, "name": n} for i, n in libraries.refresh(client).items()]}
    library_id = libraries.resolve(client, args["library"])
    prefix = (args.get("path_prefix") or "").strip("/").casefold()
    return {"files": [
        {"path": f.path, "kind": f.kind, "version": f.version, "size": f.size, "updated": f.updated}
        for f in client.libraries.files(library_id)
        if not prefix or f.path.casefold() == prefix or f.path.casefold().startswith(prefix + "/")]}


def _search(client: CortexClient, libraries: LibraryDirectory, args: Dict[str, Any]) -> Dict[str, Any]:
    query, = _need(args, "query")
    library = args.get("library")
    hits = client.libraries.search(
        query, library_id=libraries.resolve(client, library) if library else None,
        path_prefix=args.get("path_prefix") or None, limit=int(args.get("limit") or 10))
    if not libraries.knows([h.library_id for h in hits]):
        libraries.refresh(client)
    return {"results": [
        {"library": libraries.label(h.library_id), "path": h.path, "heading": h.heading,
         "lines": f"{h.start_line}-{h.end_line}", "snippet": h.snippet, "summary": h.summary,
         **({"shared": h.shared} if h.via == "link" else {})}
        for h in hits]}


def _read(client: CortexClient, libraries: LibraryDirectory, args: Dict[str, Any]) -> Dict[str, Any]:
    library, path = _need(args, "library", "path")
    file = client.libraries.read(
        client.libraries.find(libraries.resolve(client, library), path).id)
    if file.content is None:
        raise InvalidRequestError(f"{file.path} is not a text file")
    rows = file.content.splitlines()
    result = {"path": file.path, "version": file.version, "total_lines": len(rows)}
    if not args.get("lines"):
        return {**result, "content": file.content}
    first, _, last = str(args["lines"]).partition("-")
    try:
        start, end = int(first), int(last or first)
    except ValueError:
        start, end = 0, 0
    if start < 1 or end < start:
        raise InvalidRequestError('lines must look like "40-80"')
    return {**result, "lines": f"{start}-{min(end, len(rows))}",
            "content": "\n".join(rows[start - 1:end])}


def _written(result: Any) -> Dict[str, Any]:
    done = {"path": result.file.path, "version": result.file.version, "merged": result.merged}
    if result.conflict is not None:
        done["conflict"] = (f"{result.file.path} was not changed: someone else edited the same "
                            f"lines. Your text was saved as {result.conflict.path}")
    return done


def _write(client: CortexClient, libraries: LibraryDirectory, args: Dict[str, Any]) -> Dict[str, Any]:
    library, path, content = _need(args, "library", "path", "content")
    library_id, summary = libraries.resolve(client, library), args.get("summary")
    try:
        existing = client.libraries.find(library_id, path)
    except NotFoundError:
        return _written(client.libraries.create(library_id, path, content, summary=summary))
    if args.get("base_version") is None:
        raise ConflictError(f"{existing.path} already exists at version {existing.version}: read "
                            "it and pass base_version, or use library_edit_section")
    return _written(client.libraries.edit(
        existing.id, content, base_version=int(args["base_version"]), summary=summary))


def _edit_section(client: CortexClient, libraries: LibraryDirectory,
                  args: Dict[str, Any]) -> Dict[str, Any]:
    library, path, heading, body = _need(args, "library", "path", "heading", "body")
    file = client.libraries.find(libraries.resolve(client, library), path)
    version = args.get("base_version")
    return _written(client.libraries.edit_section(
        file.id, heading, body, base_version=None if version is None else int(version),
        summary=args.get("summary")))


HANDLERS: Dict[str, Callable[[CortexClient, LibraryDirectory, Dict[str, Any]], Dict[str, Any]]] = {
    "library_list": _list,
    "library_search": _search,
    "library_read": _read,
    "library_write": _write,
    "library_edit_section": _edit_section,
}
