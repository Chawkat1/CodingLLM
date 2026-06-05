"""
Part B — Terminal Agent (Local)
================================
An agentic coding assistant that runs in your terminal, powered by
your custom fine-tuned Qwen model served via Ollama.

Design from review:
  - Hard limits: max_turns=15, max_tool_calls_per_turn=3, max_total_tool_calls=50
  - Streaming: token-by-token with clear UI signals
  - Sliding window: last 3 turns in context, older turns hard-dropped
  - Error recovery: tool failures → structured JSON error → LLM retries
  - Explicit permission policy for BashTool
  - Context budget: 4096 tokens (tool defs 400, RAG 0-512, history 2000, gen 500)
  - Serial tool execution only (no parallel — avoids race conditions)
"""
import os
import sys
import json
import subprocess
import re
import glob
import time
import signal
from pathlib import Path
from typing import Optional

try:
    import requests
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests", "-q"])
    import requests

# ── Configuration ──────────────────────────────────────────────────────

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.environ.get("AGENT_MODEL", "springboot-coder")
MAX_TURNS = 15
MAX_TOOL_CALLS_PER_TURN = 3
MAX_TOTAL_TOOL_CALLS = 50
MAX_TOOL_OUTPUT_CHARS = 500
CONTEXT_WINDOW = 4096
HISTORY_WINDOW = 3  # Keep last N turns in context

# ── Permission Policy ─────────────────────────────────────────────────

# Commands that are ALWAYS blocked (regex patterns)
BLOCKED_COMMANDS = [
    r'rm\s+(-rf|-r)\s',
    r'git\s+push',
    r'curl\s+.*\|\s*sh',
    r'chmod\s',
    r'sudo\s',
    r'format\s',
    r'del\s+/[fFsS]',
    r'rmdir\s+/[sS]',
    r'mkfs\.',
    r'dd\s+if=',
]

# Paths that are ALWAYS blocked (for read/write)
BLOCKED_PATHS = [
    '.env', '.git/', '.ssh/', '.aws/',
    '/etc/', 'C:\\Windows', '/usr/', '/bin/',
]

PROJECT_ROOT = None  # Set at startup


def is_path_safe(filepath: str) -> bool:
    """Check if a filepath is within the project root and not blocked."""
    if PROJECT_ROOT is None:
        return True

    abs_path = os.path.abspath(filepath)
    abs_root = os.path.abspath(PROJECT_ROOT)

    # Must be inside project root
    if not abs_path.startswith(abs_root):
        return False

    # Check blocked paths
    for blocked in BLOCKED_PATHS:
        if blocked in filepath:
            return False

    return True


def is_command_safe(command: str) -> bool:
    """Check if a shell command is safe to auto-execute."""
    for pattern in BLOCKED_COMMANDS:
        if re.search(pattern, command, re.IGNORECASE):
            return False
    return True


# ── Tool Definitions (compressed for context budget) ───────────────────

TOOLS = [
    {
        "name": "FileReadTool",
        "description": "Read a file's contents. Args: {\"path\": \"relative/path\"}",
        "auto_approve": True,
    },
    {
        "name": "FileEditTool",
        "description": "Write/replace file content. Args: {\"path\": \"relative/path\", \"content\": \"new content\"}",
        "auto_approve": False,
    },
    {
        "name": "BashTool",
        "description": "Run a shell command. Args: {\"command\": \"shell command\"}",
        "auto_approve": False,
    },
    {
        "name": "ListFilesTool",
        "description": "List files in a directory. Args: {\"path\": \"relative/path\", \"pattern\": \"*.java\"}",
        "auto_approve": True,
    },
    {
        "name": "GrepTool",
        "description": "Search file contents. Args: {\"pattern\": \"search term\", \"path\": \"relative/path\"}",
        "auto_approve": True,
    },
]


def get_tool_definitions_prompt() -> str:
    """Compressed tool definitions for system prompt (~300 tokens)."""
    lines = [
        "You have access to the following tools. To call a tool, output:",
        "<tool_call>{\"name\": \"ToolName\", \"arguments\": {\"key\": \"value\"}}</tool_call>",
        "",
        "Available tools:",
    ]
    for tool in TOOLS:
        lines.append(f"- {tool['name']}: {tool['description']}")
    lines.append("")
    lines.append("After receiving tool results, you may call another tool or provide your final answer.")
    lines.append("If no tool is needed, just respond directly with text.")
    return '\n'.join(lines)


# ── Tool Execution ─────────────────────────────────────────────────────

def execute_tool(tool_name: str, arguments: dict) -> dict:
    """
    Execute a tool and return structured result.
    All errors are caught and returned as JSON — never crash the loop.
    """
    try:
        if tool_name == "FileReadTool":
            return _exec_file_read(arguments)
        elif tool_name == "FileEditTool":
            return _exec_file_edit(arguments)
        elif tool_name == "BashTool":
            return _exec_bash(arguments)
        elif tool_name == "ListFilesTool":
            return _exec_list_files(arguments)
        elif tool_name == "GrepTool":
            return _exec_grep(arguments)
        else:
            return {"error": f"Unknown tool: {tool_name}", "tool": tool_name}
    except Exception as e:
        return {"error": str(e), "tool": tool_name}


def _exec_file_read(args: dict) -> dict:
    filepath = args.get("path", "")
    if not is_path_safe(filepath):
        return {"error": f"Path blocked by security policy: {filepath}", "tool": "FileReadTool"}

    if not os.path.exists(filepath):
        return {"error": f"File not found: {filepath}", "tool": "FileReadTool"}

    # Detect binary files
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError:
        return {"error": f"Binary file, cannot read as text: {filepath}", "tool": "FileReadTool"}

    return {"result": _truncate(content), "tool": "FileReadTool", "path": filepath}


def _exec_file_edit(args: dict) -> dict:
    filepath = args.get("path", "")
    content = args.get("content", "")

    if not is_path_safe(filepath):
        return {"error": f"Path blocked by security policy: {filepath}", "tool": "FileEditTool"}

    # Create backup if file exists
    if os.path.exists(filepath):
        backup = filepath + ".bak"
        try:
            import shutil
            shutil.copy2(filepath, backup)
        except Exception:
            pass

    # Create parent dirs if needed
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

    return {"result": f"File written: {filepath} ({len(content)} chars)", "tool": "FileEditTool"}


def _exec_bash(args: dict) -> dict:
    command = args.get("command", "")

    if not is_command_safe(command):
        return {"error": f"Command blocked by security policy: {command}", "tool": "BashTool"}

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,  # Hard 30-second timeout
            cwd=PROJECT_ROOT,
        )
        output = result.stdout + result.stderr
        return {
            "result": _truncate(output),
            "exit_code": result.returncode,
            "tool": "BashTool",
        }
    except subprocess.TimeoutExpired:
        return {"error": f"Command timed out after 30 seconds: {command}", "tool": "BashTool"}


def _exec_list_files(args: dict) -> dict:
    path = args.get("path", ".")
    pattern = args.get("pattern", "*")

    if not is_path_safe(path):
        return {"error": f"Path blocked: {path}", "tool": "ListFilesTool"}

    search_path = os.path.join(path, "**", pattern)
    files = glob.glob(search_path, recursive=True)
    files = [f for f in files[:100]]  # Cap at 100 results

    return {"result": '\n'.join(files), "count": len(files), "tool": "ListFilesTool"}


def _exec_grep(args: dict) -> dict:
    pattern = args.get("pattern", "")
    path = args.get("path", ".")

    if not is_path_safe(path):
        return {"error": f"Path blocked: {path}", "tool": "GrepTool"}

    try:
        result = subprocess.run(
            ["grep", "-rn", "--include=*.java", "--include=*.py", "--include=*.xml",
             pattern, path],
            capture_output=True, text=True, timeout=15, cwd=PROJECT_ROOT,
        )
        return {"result": _truncate(result.stdout), "tool": "GrepTool"}
    except FileNotFoundError:
        # grep not available (Windows) — fall back to Python
        matches = []
        for root, _, files in os.walk(path):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                        for i, line in enumerate(f, 1):
                            if pattern.lower() in line.lower():
                                matches.append(f"{fpath}:{i}: {line.strip()}")
                except Exception:
                    pass
        return {"result": _truncate('\n'.join(matches[:50])), "tool": "GrepTool"}
    except subprocess.TimeoutExpired:
        return {"error": f"Search timed out", "tool": "GrepTool"}


def _truncate(text: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Truncate tool output. Show first/last half if too long."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n\n... [{len(text) - max_chars} chars truncated] ...\n\n" + text[-half:]


# ── Tool Call Parsing ──────────────────────────────────────────────────
# The base Qwen2.5-Coder emits tool calls as ```json code blocks,
# NOT <tool_call> tags. Our fine-tuned model may learn <tool_call> from
# training data. We parse BOTH formats for robustness.

TOOL_CALL_PATTERNS = [
    # Format 1: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.DOTALL),
    # Format 2: ```json\n{"name": "...", "arguments": {...}}\n``` (base model default)
    re.compile(r'```(?:json)?\s*(\{[^`]*?"name"\s*:.*?\})\s*```', re.DOTALL),
]


def parse_tool_calls(text: str) -> list[dict]:
    """Extract tool calls from model output.
    
    Handles two formats:
      1. <tool_call>JSON</tool_call>  (trained format)
      2. ```json JSON ```            (base model default)
    """
    calls = []
    for pattern in TOOL_CALL_PATTERNS:
        for match in pattern.finditer(text):
            try:
                call = json.loads(match.group(1))
                if 'name' in call and 'arguments' in call:
                    # Avoid duplicates if both patterns match
                    if not any(c['name'] == call['name'] and c['arguments'] == call['arguments'] for c in calls):
                        calls.append(call)
            except json.JSONDecodeError:
                continue
    return calls


def strip_tool_calls(text: str) -> str:
    """Remove tool call tags/blocks from text to get the plain response."""
    result = text
    for pattern in TOOL_CALL_PATTERNS:
        result = pattern.sub('', result)
    return result.strip()


# ── Conversation Management ───────────────────────────────────────────

class Conversation:
    def __init__(self, system_prompt: str):
        self.system_prompt = system_prompt
        self.messages: list[dict] = []
        self.total_tool_calls = 0

    def add_user(self, content: str):
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str):
        self.messages.append({"role": "assistant", "content": content})

    def add_tool_result(self, tool_name: str, result: dict):
        # Format tool result as a user message (simpler than tool role for Qwen)
        result_text = json.dumps(result, indent=2)[:MAX_TOOL_OUTPUT_CHARS]
        self.messages.append({
            "role": "user",
            "content": f"[Tool Result from {tool_name}]:\n{result_text}"
        })

    def get_context_messages(self) -> list[dict]:
        """Get messages within the sliding window budget.
        
        Hard-truncates to last HISTORY_WINDOW turns. No summarization —
        it's an unsolved sub-problem that adds latency. If the user needs
        context from earlier, they restate it.
        """
        context = [{"role": "system", "content": self.system_prompt}]

        # Keep last HISTORY_WINDOW * 2 messages (user + assistant pairs)
        window = HISTORY_WINDOW * 2
        if len(self.messages) <= window:
            context.extend(self.messages)
        else:
            # Hard drop older messages — no summarization in v1
            context.extend(self.messages[-window:])

        return context


# ── Ollama API ─────────────────────────────────────────────────────────

def chat_completion(messages: list[dict], stream: bool = True):
    """Call Ollama chat API with streaming."""
    url = f"{OLLAMA_HOST}/api/chat"
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": stream,
        "options": {
            "num_ctx": CONTEXT_WINDOW,
            "temperature": 0.1,
            "top_p": 0.95,
            "repeat_penalty": 1.05,
        }
    }

    if stream:
        response = requests.post(url, json=payload, stream=True)
        response.raise_for_status()
        full_text = ""
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                full_text += token
                yield token
                if data.get("done", False):
                    break
        return full_text
    else:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]


# ── Agent Loop ─────────────────────────────────────────────────────────

def agent_turn(conv: Conversation) -> str:
    """
    Execute one agent turn:
    1. Send context to LLM
    2. Parse response for tool calls
    3. Execute tools
    4. Feed results back
    5. Repeat until final text or limits hit
    """
    tool_calls_this_turn = 0

    while tool_calls_this_turn < MAX_TOOL_CALLS_PER_TURN:
        messages = conv.get_context_messages()

        # Stream LLM response
        print("\033[90m🤔 Thinking...\033[0m", end="", flush=True)
        full_response = ""

        try:
            for token in chat_completion(messages, stream=True):
                full_response += token
                # Print tokens as they come (but not tool_call JSON)
                if '<tool_call>' not in full_response or '</tool_call>' in full_response:
                    clean = strip_tool_calls(token)
                    if clean:
                        if full_response == token or full_response.startswith(token):
                            print("\r\033[K", end="")  # Clear "Thinking..."
                        print(clean, end="", flush=True)
        except requests.ConnectionError:
            print("\n\033[91m❌ Cannot connect to Ollama. Is it running?\033[0m")
            print(f"   Start it with: ollama serve")
            return ""
        except Exception as e:
            print(f"\n\033[91m❌ LLM error: {e}\033[0m")
            return ""

        # Check for tool calls
        tool_calls = parse_tool_calls(full_response)

        if not tool_calls:
            # No tool calls → final response
            conv.add_assistant(full_response)
            print()  # Newline after streaming
            return strip_tool_calls(full_response)

        # Execute tool calls
        conv.add_assistant(full_response)

        for call in tool_calls:
            if conv.total_tool_calls >= MAX_TOTAL_TOOL_CALLS:
                print(f"\n\033[93m⚠ Max total tool calls ({MAX_TOTAL_TOOL_CALLS}) reached.\033[0m")
                return strip_tool_calls(full_response)

            tool_name = call["name"]
            tool_args = call.get("arguments", {})

            # Check if tool needs confirmation
            tool_def = next((t for t in TOOLS if t["name"] == tool_name), None)
            if tool_def and not tool_def.get("auto_approve", False):
                print(f"\n\033[93m🔧 {tool_name}({json.dumps(tool_args)[:100]})\033[0m")
                confirm = input("   Approve? (y/n): ").strip().lower()
                if confirm != 'y':
                    result = {"error": "User denied permission", "tool": tool_name}
                    conv.add_tool_result(tool_name, result)
                    conv.total_tool_calls += 1
                    tool_calls_this_turn += 1
                    continue

            print(f"\n\033[36m🔧 Calling: {tool_name}({json.dumps(tool_args)[:80]})\033[0m")
            result = execute_tool(tool_name, tool_args)

            # Show result preview
            result_preview = json.dumps(result)[:200]
            print(f"\033[90m📄 Result: {result_preview}\033[0m")

            conv.add_tool_result(tool_name, result)
            conv.total_tool_calls += 1
            tool_calls_this_turn += 1

    print(f"\n\033[93m⚠ Max tool calls per turn ({MAX_TOOL_CALLS_PER_TURN}) reached.\033[0m")
    return strip_tool_calls(full_response)


# ── REPL ───────────────────────────────────────────────────────────────

def build_system_prompt(rag_context: str = "") -> str:
    """Build the system prompt within the token budget."""
    parts = [
        "You are an expert Java and Spring Boot programmer working as a coding assistant.",
        "You can read files, edit code, search codebases, and run shell commands.",
        "Be precise, write clean code, and explain your changes.",
        "",
        get_tool_definitions_prompt(),
    ]

    if rag_context:
        parts.append("")
        parts.append(rag_context)

    return '\n'.join(parts)


def main():
    global PROJECT_ROOT

    print("\033[1m" + "=" * 60 + "\033[0m")
    print("\033[1m  🦀 SpringBoot Coder Agent\033[0m")
    print("\033[1m" + "=" * 60 + "\033[0m")
    print(f"  Model: {MODEL_NAME} via Ollama")
    print(f"  Limits: {MAX_TURNS} turns, {MAX_TOTAL_TOOL_CALLS} max tool calls (serial execution)")
    print(f"  Type 'quit' to exit, 'reset' to clear history")
    print()

    # Set project root
    if len(sys.argv) > 1:
        PROJECT_ROOT = os.path.abspath(sys.argv[1])
    else:
        PROJECT_ROOT = os.getcwd()
    print(f"  Project root: {PROJECT_ROOT}")

    # Try to load RAG index
    rag_context = ""
    try:
        from rag_indexer import CodebaseIndex
        from rag_retriever import get_rag_context
        index = CodebaseIndex(PROJECT_ROOT)
        index.build()
        print("  ✓ RAG index loaded")
    except Exception as e:
        print(f"  ⚠ RAG not available: {e}")
        index = None

    # Build conversation
    system_prompt = build_system_prompt()
    conv = Conversation(system_prompt)
    turn_number = 0

    while turn_number < MAX_TURNS:
        try:
            prompt = input("\n\033[1m> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not prompt:
            continue
        if prompt.lower() == 'quit':
            print("Goodbye!")
            break
        if prompt.lower() == 'reset':
            conv = Conversation(system_prompt)
            turn_number = 0
            print("  History cleared.")
            continue

        # Inject RAG context on first turn
        if index and turn_number == 0:
            try:
                rag_ctx = get_rag_context(index, prompt, turn_number)
                if rag_ctx:
                    conv.system_prompt = build_system_prompt(rag_ctx)
                    print(f"\033[90m  📚 RAG: injected {len(rag_ctx.split())} tokens of context\033[0m")
            except Exception:
                pass

        conv.add_user(prompt)
        print()
        response = agent_turn(conv)
        turn_number += 1

        if conv.total_tool_calls >= MAX_TOTAL_TOOL_CALLS:
            print(f"\n\033[93m⚠ Session tool call limit reached. Type 'reset' to start fresh.\033[0m")

    if turn_number >= MAX_TURNS:
        print(f"\n\033[93m⚠ Max turns ({MAX_TURNS}) reached. Type 'reset' to continue.\033[0m")


if __name__ == "__main__":
    main()
