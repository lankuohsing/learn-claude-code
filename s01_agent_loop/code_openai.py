#!/usr/bin/env python3
"""
s01_agent_loop — OpenAI Chat format version

Same agent loop logic as code.py, translated from Anthropic Messages API
to OpenAI Chat Completions API (also works with any OpenAI-compatible endpoint,
e.g. SGLang serving Qwen models on 火山云).

Format differences at a glance:
┌─────────────────────────┬──────────────────────────────────────────┬────────────────────────────────────────────┐
│                         │ Anthropic Messages                       │ OpenAI Chat Completions                    │
├─────────────────────────┼──────────────────────────────────────────┼────────────────────────────────────────────┤
│ System prompt           │ system= param on create()                │ {"role":"system","content":...} in messages│
│ Tool definition         │ {"name":..., "input_schema":{...}}       │ {"type":"function","function":{...}}        │
│ Tool params key         │ input_schema                             │ parameters (same JSON Schema body)          │
│ Response object         │ response.content (list of blocks)        │ response.choices[0].message                 │
│ Stop signal             │ response.stop_reason == "tool_use"       │ finish_reason == "tool_calls"               │
│ Tool call details       │ block.id, block.input["command"]         │ tc.id, json.loads(tc.function.arguments)   │
│ Tool result role        │ "user" wrapping list of tool_result dicts│ "tool" — one message per result             │
│ Tool result id key      │ tool_use_id                              │ tool_call_id                                │
└─────────────────────────┴──────────────────────────────────────────┴────────────────────────────────────────────┘

Config loading:
  llm_config.yaml          — model id, max_tokens, timeout  (committed)
  llm_secrets.local.yaml   — base_url, api_key              (gitignored)

Usage:
    pip install -r requirements.txt
    cp llm_secrets.local.yaml.example llm_secrets.local.yaml
    # edit llm_secrets.local.yaml with your endpoint
    python s01_agent_loop/code_openai.py
"""

import json
import os
import subprocess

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

# ── Config loading ────────────────────────────────────────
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
                    cfg[k].update(v)   # shallow merge nested sections
                else:
                    cfg[k] = v
    return cfg

_cfg = _load_config()

base_url = _cfg.get("provider", {}).get("base_url") or os.getenv("OPENAI_BASE_URL")
api_key  = _cfg.get("provider", {}).get("api_key")  or os.getenv("OPENAI_API_KEY", "empty")
MODEL      = _cfg.get("model", {}).get("id")        or os.getenv("MODEL_ID", "Qwen/Qwen2.5-72B-Instruct")
MAX_TOKENS = _cfg.get("model", {}).get("max_tokens", 8000)
TIMEOUT    = _cfg.get("model", {}).get("timeout", 120)

client = OpenAI(base_url=base_url, api_key=api_key)

SYSTEM = _cfg.get("agent", {}).get("system_prompt", "You are a coding agent at {cwd}. Use bash to solve tasks. Act, don't explain.").format(cwd=os.getcwd())

# ── Tool definition ───────────────────────────────────────
# Anthropic: {"name": "bash", "description": ..., "input_schema": {...}}
# OpenAI:    {"type": "function", "function": {"name": "bash", "description": ..., "parameters": {...}}}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}]


# ── Tool execution ────────────────────────────────────────
def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):#  后续可以改成用户确认是否执行危险命令
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, timeout=TIMEOUT)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Timeout ({TIMEOUT}s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


# ── The core loop ─────────────────────────────────────────
def agent_loop(messages: list):
    while True:
        # ❶ Call the model — same intent as client.messages.create() in Anthropic
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=MAX_TOKENS,
        )

        msg = response.choices[0].message

        # ❷ Append assistant turn
        #    Anthropic: messages.append({"role":"assistant","content": response.content})
        #    OpenAI:    reconstruct a plain dict (pydantic model → dict)
        assistant_turn: dict = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_turn["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_turn)

        # ❸ Stop check
        #    Anthropic: response.stop_reason != "tool_use"
        #    OpenAI:    finish_reason != "tool_calls"
        if response.choices[0].finish_reason != "tool_calls":
            return

        # ❹ Execute tools and feed results back
        #    Anthropic: one user message with a list of tool_result dicts
        #    OpenAI:    one "tool" role message *per* result
        for tc in msg.tool_calls:
            if tc.function.name == "bash":
                args = json.loads(tc.function.arguments)
                print(f"\033[33m$ {args['command']}\033[0m")
                output = run_bash(args["command"])
                print(output[:200])
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,   # Anthropic uses "tool_use_id"
                    "content": output,
                })


# ── Entry point ───────────────────────────────────────────
if __name__ == "__main__":
    print("s01: Agent Loop (OpenAI Chat format)")
    print("输入问题，回车发送。输入 q 退出。\n")

    # System prompt lives in the messages list (not a separate param)
    history: list = [{"role": "system", "content": SYSTEM}]

    while True:
        try:
            query = input("\033[36ms01 >> \033[0m")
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
