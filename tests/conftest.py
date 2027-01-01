import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The stub `agent` package (test double for Hermes' own `agent.memory_provider`
# / `agent.memory_manager` — see tests/stub_hermes/agent/memory_provider.py for
# why this exists instead of a real dependency) must resolve before the
# plugin package does its `from agent.memory_provider import ...` at import
# time.
sys.path.insert(0, str(ROOT / "tests" / "stub_hermes"))

# Load the plugin the way Hermes does: as a package under a name of its own, never through
# sys.path. Its directory is called `cortexlayer` (Hermes finds a provider by directory name),
# so putting its parent on sys.path would hide the `cortexlayer` package it imports.
_plugin_dir = ROOT / "plugins" / "memory" / "cortexlayer"
_spec = importlib.util.spec_from_file_location(
    "cortexlayer_hermes_plugin", _plugin_dir / "__init__.py",
    submodule_search_locations=[str(_plugin_dir)])
_module = importlib.util.module_from_spec(_spec)
sys.modules["cortexlayer_hermes_plugin"] = _module
_spec.loader.exec_module(_module)
