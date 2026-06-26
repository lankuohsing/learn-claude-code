#!/usr/bin/env python3
"""
s02_tool_use — OpenAI Chat format version

Translates s02's 5-tool + dispatch-map pattern from Anthropic Messages API
to OpenAI Chat Completions API.

Key s02 additions vs s01:
  + 4 new tools: read_file, write_file, edit_file, glob
  + TOOL_HANDLERS dispatch dict (replaces hardcoded run_bash)
  + safe_path path validation for file tools

Anthropic → OpenAI translation notes (on top of s01 differences):
  - Tool dispatch: block.input is already a dict  →  tc.function.arguments is a JSON *string*, needs json.loads()
  - Everything else (finish_reason, tool role, message structure) same as s01

Config: llm_config.yaml (committed) + llm_secrets.local.yaml (gitignored)

Usage:
    python s02_tool_use/code_openai.py
"""

import glob as g
import json
import os
import subprocess
from pathlib import Path

try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass

import yaml
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

# ── Config loading (same helper as s01/code_openai.py) ────
def _load_config() -> dict:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg: dict = {}
    for fname in ("llm_config.yaml", "llm_secrets.local.yaml"):
        path = os.path.join(root, fname)
        if os.path.exists(path):
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            for k, v in data.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
    return cfg

_cfg = _load_config()

base_url   = _cfg.get("provider", {}).get("base_url") or os.getenv("OPENAI_BASE_URL")
api_key    = _cfg.get("provider", {}).get("api_key")  or os.getenv("OPENAI_API_KEY", "empty")
MODEL      = _cfg.get("model", {}).get("id")          or os.getenv("MODEL_ID", "Qwen/Qwen2.5-72B-Instruct")
MAX_TOKENS = _cfg.get("model", {}).get("max_tokens", 8000)
TIMEOUT    = _cfg.get("model", {}).get("timeout", 120)

WORKDIR = Path.cwd()
client  = OpenAI(base_url=base_url, api_key=api_key)
SYSTEM  = _cfg.get("agent", {}).get("system_prompt", "You are a coding agent at {cwd}. Use tools to solve tasks. Act, don't explain.").format(cwd=WORKDIR)


# ═══════════════════════════════════════════════════════════
#  Tool implementations (identical to s02/code.py)
# ═══════════════════════════════════════════════════════════

def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Timeout ({TIMEOUT}s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = safe_path(path)
        text = file_path.read_text()
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


def run_glob(pattern: str) -> str:
    try:
        results = [m for m in g.glob(pattern, root_dir=WORKDIR)
                   if (WORKDIR / m).resolve().is_relative_to(WORKDIR)]
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        return f"Error: {e}"


# ═══════════════════════════════════════════════════════════
#  Tool definitions — OpenAI format
#  Anthropic: {"name": ..., "input_schema": {...}}
#  OpenAI:    {"type": "function", "function": {"name": ..., "parameters": {...}}}
# ═══════════════════════════════════════════════════════════

TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read file contents.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write content to a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
    }},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace exact text in a file once.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]},
    }},
    {"type": "function", "function": {
        "name": "glob",
        "description": "Find files matching a glob pattern.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
    }},
]

# ═══════════════════════════════════════════════════════════
#  Dispatch map (same concept as s02/code.py)
# ═══════════════════════════════════════════════════════════

TOOL_HANDLERS = {
    "bash":       run_bash,
    "read_file":  run_read,
    "write_file": run_write,
    "edit_file":  run_edit,
    "glob":       run_glob,
}


# ═══════════════════════════════════════════════════════════
#  Agent loop — same structure as s01/code_openai.py
#  Only the tool-execution block changes:
#    s01: hardcoded run_bash(args["command"])
#    s02: TOOL_HANDLERS[name](**args)   ← dispatch
#
#  Critical Anthropic→OpenAI difference in tool dispatch:
#    Anthropic: block.input  is already a dict   → handler(**block.input)
#    OpenAI:    tc.function.arguments is a JSON string → handler(**json.loads(...))
# ═══════════════════════════════════════════════════════════

def agent_loop(messages: list):
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=MAX_TOKENS,
        )

        msg = response.choices[0].message

        # Append assistant turn
        assistant_turn: dict = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_turn["tool_calls"] = [
                {"id": tc.id, "type": tc.type,
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        messages.append(assistant_turn)

        if response.choices[0].finish_reason != "tool_calls":
            return

        # Execute tools and feed results back (one "tool" message per result)
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)   # ← JSON string, must parse
            print(f"\033[33m> {name}\033[0m")
            handler = TOOL_HANDLERS.get(name)
            output = handler(**args) if handler else f"Unknown tool: {name}"
            print(str(output)[:200])
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": output,
            })


# ── Entry point ───────────────────────────────────────────
if __name__ == "__main__":
    print("s02: Tool Use (OpenAI Chat format)")
    print("输入问题，回车发送。输入 q 退出。\n")

    history: list = [{"role": "system", "content": SYSTEM}]

    while True:
        try:
            query = input("\033[36ms02 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        last = history[-1]
        if isinstance(last, dict) and last.get("content"):
            print(last["content"])
        print()
