# cortexlayer-hermes-plugin

[CortexLayer](https://www.cortexlayer.net) for [Hermes](https://hermes-agent.nousresearch.com/):
your agent finds and keeps notes in your libraries, the same files you open and edit yourself.

- **Before a reply**, sections of your files that match the message are added to it, with the
  library, path and lines they came from (at most 5 sections and 3,000 characters).
- **Tools** let the agent work with files: `library_list`, `library_search`, `library_read`,
  `library_write` and `library_edit_section`.
- **Before Hermes shortens a long chat**, what was said is added to a dated note, if you chose a
  library for it. Nothing else of your chats is saved.

It fills Hermes' memory-provider slot, because that is what lets a plugin act on each message. To
use only the tools, connect CortexLayer's MCP server instead: see
[docs.cortexlayer.net/docs/agents/hermes](https://docs.cortexlayer.net/docs/agents/hermes).

## Install

```
hermes plugins install cortexlayer
hermes plugins enable cortexlayer
hermes memory setup
```

In the setup, select `cortexlayer` and give:

- **API key** (required): create one at [cortexlayer.net](https://www.cortexlayer.net) under Keys.
  Hermes keeps it in its `.env` as `CORTEX_API_KEY`. The agent can reach what the key can reach.
- **Library for session notes** (optional): the name of a library, or `Team/Notes` for the library
  Notes in the hive mind Team. Until you choose one, no chat is saved. Answer `none` to stop.
  The choice is kept in `$HERMES_HOME/cortex/config.json` as `session_library`.

To run a checkout of this repo, copy `plugins/memory/cortexlayer/` to
`$HERMES_HOME/plugins/cortexlayer/`. Hermes finds a provider by the directory's name, so keep it.

## Upgrading from 0.1

Version 0.1 kept a memory of each chat. The plugin no longer has memory: it works with the files in
your libraries instead.

```
hermes plugins update cortexlayer
hermes memory setup
```

- **Your API key is kept.** In the setup, press Enter to leave it as it is. The setup is only
  needed to choose a library for session notes; recall and the tools work without it.
- **Chats are no longer saved after every reply.** See [Session notes](#session-notes).
- **The tools changed.** `memory_add`, `memory_retrieve`, `memory_update`, `memory_delete` and
  `memory_relink` are gone. If your own prompts name them, use `library_write`, `library_search`
  and the other `library_` tools.
- **Memories saved by 0.1 stay in your account**, but the plugin does not read them. To keep them as
  a file, sign in at [app.cortexlayer.net](https://app.cortexlayer.net), open your account and
  choose to download your memories.

## Session notes

Each chat gets one note a day, such as `Session notes/2027-01-31 1a2b3c4d.md`. It holds what you
and the agent wrote: no tool output, and no bare "ok" or "thanks". Messages over 4,000 characters
are shortened. Hermes removes secrets it recognises before the plugin sees a message.

A message is never saved twice. The plugin remembers what it saved, and checks the note before
adding to it in case an earlier answer from the server was lost.

Only chats that Hermes shortens are saved. A chat that ends before that leaves no note.

## When CortexLayer cannot be reached

Hermes replies as usual, without sections from your files, and tools answer with the error. If a
session note cannot be saved, Hermes still shortens the chat and is told that the note is missing.
If you set Hermes to shorten chats only after they are saved, it keeps the full chat instead; that
setting needs a library for session notes. Runs started by a schedule do not use the plugin.

## What is sent to CortexLayer

The plugin talks to `api.cortexlayer.net` over HTTPS with your API key, and to nothing else. It sends
the start of each message (up to 1,000 characters) to search your files, what the agent passes to
the tools, and session notes if you chose a library for them. It has no telemetry.

## Development

```
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

The tests use an in-memory server (`tests/fake_server.py`) and a stand-in for Hermes' own classes
(`tests/stub_hermes/`), since Hermes is not on PyPI. Check changes to the hooks against Hermes'
source as well: `agent/memory_provider.py` and `agent/memory_manager.py`.

| File in `plugins/memory/cortexlayer/` | What it does |
|---|---|
| `__init__.py` | The provider: setup, recall and the hooks Hermes calls |
| `tools.py` | The tools the agent can call |
| `session_notes.py` | Notes written before a chat is shortened |
| `directory.py` | Library names and ids |

## License

Apache-2.0, matching `cortexlayer-python`.
