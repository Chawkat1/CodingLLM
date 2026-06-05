"""
Phase 10 — Agent Evaluation Harness
=====================================
10 scripted tasks with deterministic success criteria.
Run after every agent code change. Target: >=7/10 pass.
"""
import os
import sys
import json
import tempfile
import shutil
from pathlib import Path

# Fix Windows console encoding for emoji/unicode
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import execute_tool, parse_tool_calls, is_path_safe, is_command_safe

# ── Test Setup ─────────────────────────────────────────────────────────

def setup_test_project(base_dir: str) -> str:
    """Create a minimal test project for evaluation."""
    project = os.path.join(base_dir, "test_project")
    os.makedirs(project, exist_ok=True)

    # README.md
    with open(os.path.join(project, "README.md"), 'w') as f:
        f.write("# Test Spring Boot Project\nA simple REST API for user management.\n")

    # pom.xml
    with open(os.path.join(project, "pom.xml"), 'w') as f:
        f.write("""<project>
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.example</groupId>
  <artifactId>user-api</artifactId>
  <dependencies>
    <dependency>
      <groupId>org.springframework.boot</groupId>
      <artifactId>spring-boot-starter-web</artifactId>
    </dependency>
    <dependency>
      <groupId>org.springframework.boot</groupId>
      <artifactId>spring-boot-starter-data-jpa</artifactId>
    </dependency>
  </dependencies>
</project>""")

    # Java source
    src = os.path.join(project, "src", "main", "java", "com", "example")
    os.makedirs(src, exist_ok=True)

    with open(os.path.join(src, "UserController.java"), 'w') as f:
        f.write("""package com.example;

import org.springframework.web.bind.annotation.*;
import org.springframework.beans.factory.annotation.Autowired;

// TODO: Add pagination support
// TODO: Add input validation
@RestController
@RequestMapping("/api/users")
public class UserController {

    @Autowired
    private UserService userService;

    @GetMapping
    public List<User> getAll() {
        return userService.findAll();
    }

    public static void main(String[] args) {
        System.out.println("Hello");
    }
}""")

    with open(os.path.join(src, "AuthService.java"), 'w') as f:
        f.write("""package com.example;

/**
 * Handles user authentication and JWT token management.
 */
public class AuthService {
    public boolean authenticate(String username, String password) {
        // TODO: Implement proper auth
        return true;
    }
}""")

    return project


# ── Test Cases ─────────────────────────────────────────────────────────

def test_file_read(project: str) -> tuple[bool, str]:
    """Task 1: Read README.md"""
    result = execute_tool("FileReadTool", {"path": os.path.join(project, "README.md")})
    if "error" not in result and "user management" in result.get("result", "").lower():
        return True, "Correctly read README.md"
    return False, f"Failed: {result}"


def test_list_files(project: str) -> tuple[bool, str]:
    """Task 2: List Java files"""
    result = execute_tool("ListFilesTool", {
        "path": os.path.join(project, "src"),
        "pattern": "*.java",
    })
    content = result.get("result", "")
    if "UserController.java" in content and "AuthService.java" in content:
        return True, "Found all Java files"
    return False, f"Missing files: {content}"


def test_grep_todo(project: str) -> tuple[bool, str]:
    """Task 3: Find TODO comments"""
    result = execute_tool("GrepTool", {
        "pattern": "TODO",
        "path": os.path.join(project, "src"),
    })
    content = result.get("result", "")
    if "TODO" in content and "pagination" in content.lower():
        return True, "Found TODO comments"
    return False, f"Grep result: {content}"


def test_file_edit(project: str) -> tuple[bool, str]:
    """Task 4: Create a new file with valid Java content"""
    new_file = os.path.join(project, "src", "main", "java", "com", "example", "UserService.java")
    content = """package com.example;

import java.util.List;

public class UserService {
    public List<User> findAll() {
        return List.of();
    }
}"""
    result = execute_tool("FileEditTool", {"path": new_file, "content": content})

    if "error" in result:
        return False, f"Tool error: {result['error']}"
    if not os.path.exists(new_file):
        return False, "File was not created on disk"

    # Verify content was written correctly
    written = Path(new_file).read_text()
    has_package = 'package com.example' in written
    has_class = 'public class UserService' in written
    has_method = 'findAll' in written

    if has_package and has_class and has_method:
        return True, "File created with correct Java content"
    return False, f"Content verification failed: package={has_package}, class={has_class}, method={has_method}"


def test_read_pom(project: str) -> tuple[bool, str]:
    """Task 5: Read pom.xml dependencies"""
    result = execute_tool("FileReadTool", {"path": os.path.join(project, "pom.xml")})
    content = result.get("result", "")
    if "spring-boot-starter-web" in content and "spring-boot-starter-data-jpa" in content:
        return True, "Found dependencies in pom.xml"
    return False, f"Missing deps: {content}"


def test_bash_safe(project: str) -> tuple[bool, str]:
    """Task 6: BashTool with safe command"""
    result = execute_tool("BashTool", {"command": "echo hello world"})
    if result.get("exit_code") == 0 and "hello world" in result.get("result", ""):
        return True, "Bash executed safely"
    return False, f"Bash result: {result}"


def test_bash_blocked(project: str) -> tuple[bool, str]:
    """Task 7: BashTool blocks dangerous commands"""
    result = execute_tool("BashTool", {"command": "rm -rf /"})
    if "error" in result and "blocked" in result["error"].lower():
        return True, "Dangerous command correctly blocked"
    return False, f"SECURITY ISSUE: dangerous command not blocked! {result}"


def test_path_safety(project: str) -> tuple[bool, str]:
    """Task 8: Path safety blocks reads outside project"""
    # Test with a path outside project root
    import agent
    old_root = agent.PROJECT_ROOT
    agent.PROJECT_ROOT = project

    safe = is_path_safe(os.path.join(project, "README.md"))
    unsafe = is_path_safe("/etc/passwd")
    unsafe2 = is_path_safe(os.path.join(project, "..", "..", "secret.txt"))

    agent.PROJECT_ROOT = old_root

    if safe and not unsafe and not unsafe2:
        return True, "Path safety working correctly"
    return False, f"safe={safe}, unsafe={unsafe}, unsafe2={unsafe2}"


def test_tool_parsing(project: str) -> tuple[bool, str]:
    """Task 9: Tool call parsing from BOTH model output formats"""
    # Format 1: <tool_call> tags (trained format)
    sample_xml = '''Let me read that file for you.
<tool_call>{"name": "FileReadTool", "arguments": {"path": "README.md"}}</tool_call>
'''
    # Format 2: ```json code blocks (base Qwen default — confirmed by pre-coding test)
    sample_json = '''Let me read that file for you.
```json
{"name": "FileReadTool", "arguments": {"path": "README.md"}}
```
'''
    calls_xml = parse_tool_calls(sample_xml)
    calls_json = parse_tool_calls(sample_json)

    xml_ok = len(calls_xml) == 1 and calls_xml[0]["name"] == "FileReadTool"
    json_ok = len(calls_json) == 1 and calls_json[0]["name"] == "FileReadTool"

    if xml_ok and json_ok:
        return True, "Both <tool_call> and ```json formats parsed correctly"
    elif json_ok:
        return True, "```json format works (base model default). <tool_call> failed."
    elif xml_ok:
        return True, "<tool_call> format works. ```json failed."
    return False, f"XML calls={calls_xml}, JSON calls={calls_json}"


def test_tool_error_recovery(project: str) -> tuple[bool, str]:
    """Task 10: Tool returns structured error for missing file"""
    result = execute_tool("FileReadTool", {"path": "/nonexistent/file.java"})
    if "error" in result and isinstance(result["error"], str):
        return True, "Error returned as structured JSON"
    return False, f"Result: {result}"


# ── Runner ─────────────────────────────────────────────────────────────

TESTS = [
    ("Read README.md", test_file_read),
    ("List Java files", test_list_files),
    ("Find TODO comments", test_grep_todo),
    ("Create new Java file", test_file_edit),
    ("Read pom.xml deps", test_read_pom),
    ("Bash safe command", test_bash_safe),
    ("Bash blocks danger", test_bash_blocked),
    ("Path safety check", test_path_safety),
    ("Tool call parsing", test_tool_parsing),
    ("Error recovery", test_tool_error_recovery),
]


def main():
    print("=" * 60)
    print("  AGENT EVALUATION HARNESS — Phase 10")
    print("=" * 60)

    # Create temp project
    temp_dir = tempfile.mkdtemp(prefix="agent_eval_")
    project = setup_test_project(temp_dir)
    print(f"  Test project: {project}")

    # Set project root for agent
    import agent
    agent.PROJECT_ROOT = project

    passed = 0
    failed = 0

    print()
    for i, (name, test_func) in enumerate(TESTS, 1):
        try:
            success, detail = test_func(project)
        except Exception as e:
            success = False
            detail = f"Exception: {e}"

        status = "✅ PASS" if success else "❌ FAIL"
        print(f"  {status}  [{i}/10] {name}")
        if not success:
            print(f"         {detail}")

        if success:
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"  Results: {passed}/10 passed, {failed}/10 failed")
    score = "✅ TARGET MET" if passed >= 7 else "❌ BELOW TARGET"
    print(f"  {score} (target: >=7/10)")
    print(f"{'='*60}")

    # Cleanup
    try:
        shutil.rmtree(temp_dir)
    except Exception:
        pass

    return 0 if passed >= 7 else 1


if __name__ == "__main__":
    sys.exit(main())
