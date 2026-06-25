# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```sh
pip install -r requirements.txt   # anthropic, python-dotenv, pyyaml
cp .env.example .env              # set ANTHROPIC_API_KEY and MODEL_ID
```

The `.env` file must have `ANTHROPIC_API_KEY` and `MODEL_ID` set. Supports Anthropic-compatible providers via `ANTHROPIC_BASE_URL` (see `.env.example` for MiniMax, GLM, Kimi, DeepSeek endpoints).

## Running Code

Each chapter (`s01_agent_loop/` through `s20_comprehensive/`) has a standalone `code.py`:

```sh
python s01_agent_loop/code.py        # start here
python s20_comprehensive/code.py     # all mechanisms combined
```

Legacy agents (12-lesson track) live in `agents/`:

```sh
python agents/s01_agent_loop.py
python agents/s_full.py
```

Web app (renders legacy docs/ track):

```sh
cd web && npm install && npm run dev   # http://localhost:3000
```

`npm run dev` auto-runs `npm run extract` first (extracts content from `docs/` into `web/src/data/`).

## Tests

```sh
pytest tests/                        # run all tests
pytest tests/test_agents_smoke.py    # syntax-check all legacy agents
pytest tests/test_compaction_tool_pairs.py  # compaction logic unit tests
```

Tests in `tests/` mock out `anthropic` and `dotenv` so they run without API keys.

## Repository Architecture

This is a **harness engineering tutorial**, not an agent framework. The core insight: agency comes from the model; this repo teaches you to build the environment the model operates in.

### Two Parallel Tracks

| Track | Location | Chapters |
|---|---|---|
| Current (canonical) | `s01_*` ... `s20_*` at root | 20 lessons |
| Legacy | `agents/`, `docs/`, `web/` | 12 lessons |

Chapter numbers do **not** align between tracks (e.g., legacy s03 = current s05). See the mapping table in `README.md`.

### Chapter Structure (current track)

Every `s##_*` folder has the same layout:
```
README.md        # Chinese narrative (primary)
README.en.md     # English translation
README.ja.md     # Japanese translation
code.py          # standalone runnable — no imports from other chapters
images/          # SVG diagrams
```

Each `code.py` is **self-contained**: it re-implements the cumulative harness up to that lesson. They don't import from each other.

### Skills System (`skills/`)

Skill folders used by `s07_skill_loading`. Each contains a `SKILL.md` with YAML frontmatter (`name`, `description`) followed by the skill content injected into context on demand:

```
skills/agent-builder/   # agent design patterns
skills/code-review/     # code review checklist
skills/mcp-builder/     # MCP plugin authoring
skills/pdf/             # PDF processing
```

### Web App (`web/`)

Next.js 16 app with App Router and Tailwind v4. Renders the legacy `docs/` track with interactive visualizations. Key structure:

- `web/scripts/extract-content.ts` — prebuild script that reads `docs/` markdown and writes structured JSON to `web/src/data/`
- `web/src/app/[locale]/` — i18n routing (zh/en/ja)
- `web/src/components/` — lesson viewer, code viewer, execution flow diagrams
- `web/src/hooks/` — `useSimulator` drives the step-through agent loop visualization

### The Core Pattern

Every `code.py` is a variation of this loop — the loop never changes, only the harness around it:

```python
while True:
    response = client.messages.create(model=MODEL, messages=messages, tools=TOOLS)
    if response.stop_reason != "tool_use":
        break
    # execute tools, append results, loop
```

The 20 lessons layer mechanisms onto this loop: permissions (s03), hooks (s04), planning (s05), subagents (s06), skill loading (s07), context compaction (s08), memory (s09), system prompt assembly (s10), error recovery (s11), task graphs (s12), background tasks (s13), cron (s14), agent teams (s15–s17), worktree isolation (s18), MCP (s19).
