"""An in-memory stand-in for the library part of CortexLayer's REST API."""

import json
from typing import Dict, List, Optional
from urllib.parse import unquote

import httpx


class FakeServer:
    def __init__(self) -> None:
        self.libraries = [
            {"id": "lib-1", "name": "Notes", "project_id": None},
            {"id": "lib-2", "name": "Plans", "project_id": "org-1"},
        ]
        self.files: Dict[str, dict] = {}
        self.requests: List[str] = []
        self.searches: List[dict] = []
        self.snippet_chars = 300
        self.fail: Optional[httpx.Response] = None
        self.down = False
        self.lose_next_answer = False  # do the write, then drop the connection

    def add(self, library: str, path: str, content: str) -> dict:
        file = {"id": f"file-{len(self.files) + 1}", "library": library, "path": path,
                "version": 1, "kind": "text", "content": content}
        self.files[file["id"]] = file
        return file

    def text(self, path: str) -> str:
        return next(f["content"] for f in self.files.values() if f["path"] == path)

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = unquote(request.url.path)
        self.requests.append(f"{request.method} {path}")
        if self.down:
            raise httpx.ConnectError("no route", request=request)
        if self.fail is not None:
            return self.fail
        body = json.loads(request.content) if request.content else {}
        answer = self._answer(request.method, path, request.url.params, body)
        if self.lose_next_answer and request.method in ("POST", "PUT"):
            self.lose_next_answer = False
            raise httpx.ReadTimeout("too slow", request=request)
        return answer

    def _answer(self, method, path, params, body) -> httpx.Response:
        ok = lambda data: httpx.Response(200, json=data)  # noqa: E731
        plain = lambda f: {k: v for k, v in f.items() if k != "content"}  # noqa: E731
        parts = path.strip("/").split("/")[1:]
        if parts == ["orgs"]:
            return ok({"orgs": [{"org_id": "org-1", "name": "Team", "role": "owner"}]})
        if parts == ["libraries"]:
            scope = params.get("project_id")
            return ok({"libraries": [x for x in self.libraries if x["project_id"] == scope]})
        if parts == ["libraries", "search"]:
            self.searches.append(dict(params))
            return ok({"results": [
                {"file_id": f["id"], "library": f["library"], "path": f["path"], "heading": "Top",
                 "start_line": 1, "end_line": 3, "version": f["version"], "score": 1.0,
                 "snippet": f["content"][:self.snippet_chars]}
                for f in self.files.values()
                if params.get("library") in (None, f["library"])][:int(params["limit"])]})
        if parts[0] == "libraries" and method == "GET":
            return ok({"files": [plain(f) for f in self.files.values() if f["library"] == parts[1]]})
        if parts[0] == "libraries" and method == "POST":
            return ok(plain(self.add(parts[1], body["path"], body["content"])))
        file = self.files.get(parts[1]) if parts[0] == "files" else None
        if file is None:
            return httpx.Response(404, json={"error": "not found"})
        if method == "PUT":
            if body["base_version"] != file["version"]:
                copy = self.add(file["library"], f"{file['path']} (conflict)", body["content"])
                return ok({**plain(file), "conflict": plain(copy)})
            file.update(content=body["content"], version=file["version"] + 1)
            return ok(plain(file))
        return ok(file)
