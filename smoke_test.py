"""Quick smoke test: agent + real Ollama model (non-interactive)."""
import sys, os
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent
agent.PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
agent.MODEL_NAME = "qwen2.5-coder:1.5b-instruct"

# Test 1: Can the agent parse a tool call from the real model?
print("=" * 60)
print("  SMOKE TEST: Agent + Ollama 1.5B")
print("=" * 60)

print("\n--- Test: Ask model to read a file ---")
conv = agent.Conversation(agent.build_system_prompt())
conv.add_user("Read the file README.md and tell me what it says.")

import time
start = time.time()
response = agent.agent_turn(conv)
elapsed = time.time() - start

print(f"\n--- Response ({elapsed:.1f}s) ---")
print(response[:500] if response else "[no response]")
print(f"\n--- Tool calls made: {conv.total_tool_calls} ---")
print(f"--- Messages in context: {len(conv.messages)} ---")

if conv.total_tool_calls > 0:
    print("\n✅ SUCCESS: Model made tool calls via the agent loop!")
else:
    print("\n⚠️  Model did NOT make tool calls. It may have answered directly.")
    print("   This is expected for the base model — fine-tuning should improve this.")
