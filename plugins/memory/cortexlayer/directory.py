"""Names for libraries: what the agent and the setup call them, and the ids the API wants."""

from __future__ import annotations

from typing import Dict, List, Optional

from cortexlayer.errors import InvalidRequestError, NotFoundError, PermissionDeniedError


class LibraryDirectory:
    """The libraries one API key can reach.

    A personal library is called by its name, a hive mind's by ``<hive mind>/<name>``, so that
    a plain name never means a library other people can read. An id always works too.
    """

    def __init__(self) -> None:
        self._labels: Dict[str, str] = {}

    def refresh(self, client) -> Dict[str, str]:
        """``{library id: name}``, read again from the server."""
        labels = {library.id: library.name for library in client.libraries.list()}
        try:
            hive_minds = client.hive_minds()
        except PermissionDeniedError:  # a server that lists them for signed-in people only
            hive_minds = []
        for hive_mind in hive_minds:
            for library in client.libraries.list(project_id=hive_mind.id):
                labels[library.id] = f"{hive_mind.name}/{library.name}"
        self._labels = labels
        return labels

    def label(self, library_id: str) -> str:
        """The name of a library, or its id while the name is not known. No request."""
        return self._labels.get(library_id, library_id)

    def knows(self, library_ids: List[str]) -> bool:
        return all(library_id in self._labels for library_id in library_ids)

    def resolve(self, client, name: str) -> str:
        """The id of the library called ``name``."""
        name = str(name)
        found = self._match(name)
        if found is None:
            self.refresh(client)
            found = self._match(name)
        if found is None:
            known = ", ".join(sorted(self._labels.values())) or "none yet"
            raise NotFoundError(f"no library called {name!r} (libraries: {known})", status=404)
        return found

    def _match(self, name: str) -> Optional[str]:
        if name in self._labels:
            return name
        wanted = name.strip().casefold()
        ids = [i for i, label in self._labels.items() if label.casefold() == wanted]
        if len(ids) > 1:
            raise InvalidRequestError(
                f"{len(ids)} libraries are called {name!r}: use an id ({', '.join(ids)})")
        return ids[0] if ids else None
