"""
Pre-coding verification: Can Qwen2.5-Coder emit <tool_call> tags?
Tests both 1.5B (agent) and 3B (generation) models.
"""
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import requests
import json
import time

OLLAMA_HOST = "http://localhost:11434"

TOOL_PROMPT = """You have access to the following tools. To call a tool, output:
<tool_call>{"name": "ToolName", "arguments": {"key": "value"}}</tool_call>

Available tools:
- FileReadTool: Read a file's contents. Args: {"path": "relative/path"}
- BashTool: Run a shell command. Args: {"command": "shell command"}
- GrepTool: Search file contents. Args: {"pattern": "search term", "path": "relative/path"}

List all Java files in the src directory."""

MODELS = ["qwen2.5-coder:1.5b-instruct", "qwen2.5-coder:3b-instruct"]

for model in MODELS:
    print(f"\n{'='*60}")
    print(f"  Testing: {model}")
    print(f"{'='*60}")

    start = time.time()
    try:
        resp = requests.post(f"{OLLAMA_HOST}/api/chat", json={
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a coding assistant with tool access."},
                {"role": "user", "content": TOOL_PROMPT},
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 2048},
        }, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        content = data["message"]["content"]
        elapsed = time.time() - start

        print(f"\n  Response ({elapsed:.1f}s):")
        print(f"  {'-'*56}")
        print(content[:800])
        print(f"  {'-'*56}")

        # Check for tool call format
        has_tool_call = "<tool_call>" in content
        has_json = '{"name"' in content or '"name":' in content
        has_close = "</tool_call>" in content

        print(f"\n  ✅ Has <tool_call> tag:  {has_tool_call}")
        print(f"  ✅ Has JSON inside:      {has_json}")
        print(f"  ✅ Has </tool_call> tag: {has_close}")
        print(f"  ⏱️  Latency:             {elapsed:.1f}s")

        if has_tool_call and has_json:
            print(f"\n  ✅ VERDICT: {model} CAN follow <tool_call> format!")
        else:
            print(f"\n  ⚠️  VERDICT: {model} did NOT use <tool_call> format.")
            print(f"     The model may use a different format (code blocks, etc.)")
            print(f"     We may need to adapt our parser for this model's style.")

    except Exception as e:
        print(f"  ❌ Error: {e}")
