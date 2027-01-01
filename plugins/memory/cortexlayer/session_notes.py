"""Session notes: what was said in a long chat, added to a dated file before Hermes shortens it."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cortexlayer import CortexClient
from cortexlayer.errors import NotFoundError

from .directory import LibraryDirectory

logger = logging.getLogger(__name__)

FOLDER = "Session notes"
MAX_MESSAGE_CHARS = 4000  # a pasted log must not fill the note
_MAX_REMEMBERED = 20_000
_SPEAKERS = {"user": "User", "assistant": "Hermes"}
_write_lock = threading.Lock()  # chats in one Hermes process share the state file

try:
    from agent.memory_provider import is_trivial_prompt
except ImportError:  # an older Hermes
    def is_trivial_prompt(text: Optional[str]) -> bool:
        return not (text or "").strip()


def load_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps(data), encoding="utf-8")
    partial.replace(path)


def _said(message: Any) -> Optional[Tuple[str, str]]:
    """``(speaker, text)`` of a message worth keeping: no tool output, no bare "ok"."""
    if not isinstance(message, dict) or message.get("role") not in _SPEAKERS:
        return None
    content = message.get("content")
    if isinstance(content, list):  # text and images
        content = "\n".join(p["text"] for p in content
                            if isinstance(p, dict) and isinstance(p.get("text"), str))
    if not isinstance(content, str) or is_trivial_prompt(content):
        return None
    return _SPEAKERS[message["role"]], content.strip()


def _block(speaker: str, text: str) -> str:
    """One message as a quote, so that its own headings do not become the note's."""
    if len(text) > MAX_MESSAGE_CHARS:
        text = text[:MAX_MESSAGE_CHARS].rstrip() + "\n[shortened]"
    return f"**{speaker}**\n\n" + "\n".join(f"> {line}".rstrip() for line in text.splitlines())


class SessionNotes:
    """Writes one chat's notes to the library called ``library``.

    A message is written once: its digest is remembered on this computer, and the note itself is
    checked before adding to it, which covers a write whose answer never arrived.
    """

    def __init__(self, library: str, state_path: Path, session_id: str) -> None:
        self.library = library
        self._state_path = state_path
        self._session_id = session_id

    def follow(self, session_id: str) -> None:
        """Another chat starts, with a note of its own."""
        self._session_id = session_id

    def save(self, client: CortexClient, libraries: LibraryDirectory, messages: list) -> str:
        """Add the messages not saved before. Returns the note's path, or "" if there were none."""
        with _write_lock:
            saved = [d for d in load_json(self._state_path).get("saved", []) if isinstance(d, str)]
            known, blocks = set(saved), []
            for speaker, text in filter(None, map(_said, messages)):
                digest = hashlib.sha256(f"{speaker}\n{text}".encode("utf-8")).hexdigest()
                if digest not in known:
                    known.add(digest)
                    saved.append(digest)
                    blocks.append(_block(speaker, text))
            if not blocks:
                return ""
            path = self._append(client, libraries.resolve(client, self.library), blocks)
            try:
                save_json(self._state_path, {"saved": saved[-_MAX_REMEMBERED:]})
            except OSError as e:
                logger.warning("CortexLayer: could not remember what was saved: %s", e)
            return path

    def _append(self, client: CortexClient, library_id: str, blocks: List[str]) -> str:
        now = datetime.now().astimezone()
        chat = hashlib.sha256(self._session_id.encode("utf-8")).hexdigest()[:8]
        path = f"{FOLDER}/{now:%Y-%m-%d} {chat}.md"
        try:
            note = client.libraries.read(client.libraries.find(library_id, path).id)
        except NotFoundError:
            text = f"# Session notes, {now:%Y-%m-%d}\n\n" + _section(now, blocks)
            result = client.libraries.create(
                library_id, path, text, summary=f"What was said in a Hermes chat on {now:%Y-%m-%d}")
        else:
            before = (note.content or "").rstrip() + "\n\n"
            # A quote has no empty line inside it, so this matches whole messages only.
            blocks = [b for b in blocks if b + "\n\n" not in before]
            if not blocks:
                return path
            result = client.libraries.edit(
                note.id, before + _section(now, blocks), base_version=note.version)
        return result.conflict.path if result.conflict else result.file.path


def _section(now: datetime, blocks: List[str]) -> str:
    return f"## {now:%H:%M}\n\n" + "\n\n".join(blocks) + "\n"
