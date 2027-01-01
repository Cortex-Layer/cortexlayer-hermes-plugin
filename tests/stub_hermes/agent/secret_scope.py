"""Stand-in for Hermes' ``agent/secret_scope.py``: a key of the agent being served, else the
environment. ``scope`` is what Hermes fills per agent; a name missing from it has no value."""

import os
from typing import Dict, Optional

scope: Optional[Dict[str, str]] = None


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    return (os.environ if scope is None else scope).get(name, default)
