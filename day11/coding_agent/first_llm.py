import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

# ============================================================================
# ENVIRONMENT & CLIENT SETUP
# ============================================================================
_BASE_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _BASE_DIR.parent

load_dotenv(dotenv_path=_PARENT_DIR / ".env")
load_dotenv(dotenv_path=_BASE_DIR / ".env")
load_dotenv()

GROQ_API_KEY = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
MODEL_NAME = "openai/gpt-oss-120b"
MAX_RETRY_ATTEMPTS = 3

_client: Optional[Groq] = None


def get_groq_client() -> Groq:
    """Lazily initialize and return the Groq client."""
    global _client
    if _client is None:
        key = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing 'groq_api_key' in .env file.")
        _client = Groq(api_key=key)
    return _client


# ============================================================================
# CODING AGENT TOOLS
# ============================================================================
_IGNORED_DIRS = {".venv", "__pycache__", ".git", "node_modules"}


def search_files(directory: str = ".", extension: str = "") -> str:
    """
    Search for files in the given directory (defaulting to the coding_agent folder)
    and return a list of file paths.
    """
    target_dir = Path(directory)
    if not target_dir.is_absolute():
        target_dir = (_BASE_DIR / target_dir).resolve()

    if not target_dir.exists():
        return f"Error: Directory '{target_dir}' does not exist."

    matched_files: List[str] = []
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS]
        for filename in sorted(files):
            if extension and not filename.endswith(extension):
                continue
            full_path = Path(root) / filename
            try:
                rel_path = full_path.relative_to(_BASE_DIR)
                matched_files.append(str(rel_path))
            except ValueError:
                matched_files.append(str(full_path))

    if not matched_files:
        return "No matching files found."
    return "\n".join(matched_files)


def search_in_file(file_path: str, query: str = "") -> str:
    """
    Search for a text query inside a file and return matching lines with 1-based line numbers.
    If query is empty, returns all lines with their 1-based line numbers.
    """
    path = Path(file_path)
    if not path.is_absolute():
        path = (_BASE_DIR / path).resolve()

    if not path.is_file():
        return f"Error: File '{file_path}' not found."

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        return f"Error reading '{file_path}': {exc}"

    needle = query.strip().lower()
    matches: List[str] = []
    for idx, line in enumerate(lines, start=1):
        if not needle or needle in line.lower():
            matches.append(f"Line {idx}: {line}")

    if not matches:
        return f"No matches found for '{query}' in {file_path}."
    return "\n".join(matches)


def replace_line(file_path: str, line_number: int, new_line: str) -> str:
    """
    Replace a specific 1-based line number in a file with `new_line`.
    """
    path = Path(file_path)
    if not path.is_absolute():
        path = (_BASE_DIR / path).resolve()

    if not path.is_file():
        return f"Error: File '{file_path}' not found."

    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except Exception as exc:
        return f"Error reading '{file_path}': {exc}"

    if line_number < 1 or line_number > len(lines):
        return f"Error: Line number {line_number} is out of range (1-{len(lines)})."

    old_line = lines[line_number - 1].rstrip("\r\n")
    ending = "\n" if lines[line_number - 1].endswith("\n") else ""
    lines[line_number - 1] = new_line.rstrip("\r\n") + ending

    try:
        path.write_text("".join(lines), encoding="utf-8")
    except Exception as exc:
        return f"Error writing '{file_path}': {exc}"

    return (
        f"Successfully updated {file_path} at Line {line_number}.\n"
        f"  Old: {old_line}\n"
        f"  New: {new_line.rstrip()}"
    )


# ============================================================================
# TOOL SCHEMAS (STANDARD GROQ / OPENAI FORMAT)
# ============================================================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Search and list file paths in the project directory to locate files related to the bug."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory to search in (use '.' for the current folder).",
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional file extension filter, e.g. '.cpp' or '.py'.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": (
                "Search inside a file and return matching lines with their 1-based line numbers. "
                "Leave query empty to inspect the entire file with line numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to search in (e.g. 'main.cpp').",
                    },
                    "query": {
                        "type": "string",
                        "description": "Text or symbol to search for. Leave empty to view all numbered lines.",
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_line",
            "description": "Replace a single line at a given 1-based line number in a file with a new line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to modify (e.g. 'main.cpp').",
                    },
                    "line_number": {
                        "type": "integer",
                        "description": "The 1-based line number to replace.",
                    },
                    "new_line": {
                        "type": "string",
                        "description": "The replacement line content (preserving indentation).",
                    },
                },
                "required": ["file_path", "line_number", "new_line"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "search_files": search_files,
    "search_in_file": search_in_file,
    "replace_line": replace_line,
}


# ============================================================================
# CODING AGENT LOOP
# ============================================================================
SYSTEM_PROMPT = (
    "You are a helpful coding agent that fixes simple bugs in source files.\n"
    "You have three tools:\n"
    "1. `search_files`: List files in the project to find which file(s) are related to the bug.\n"
    "2. `search_in_file`: Search inside a file (or view all lines with line numbers) to find the exact buggy line.\n"
    "3. `replace_line`: Replace a specific 1-based line number with the corrected line.\n\n"
    "Follow this workflow:\n"
    "- First, locate the relevant file(s) using `search_files`.\n"
    "- Next, inspect the file using `search_in_file` to get the exact line number(s).\n"
    "- Then, fix the bug using `replace_line`.\n"
    "- Finally, explain clearly what bug was found and what line was changed."
)


def fix_bug(bug_description: str, max_retries: int = MAX_RETRY_ATTEMPTS) -> bool:
    """
    Attempt to fix the described bug using Groq LLM and file tools.
    Retries up to `max_retries` attempts if an attempt fails or does not complete.
    Returns True if fixed, False otherwise.
    """
    client = get_groq_client()
    max_steps_per_attempt = 6

    for attempt in range(1, max_retries + 1):
        print(f"\n{'=' * 60}")
        print(f"[Attempt {attempt}/{max_retries}] Starting bug fix...")
        print(f"{'=' * 60}")

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Please find and fix this bug:\n{bug_description}"},
        ]

        try:
            for step in range(1, max_steps_per_attempt + 1):
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                )
                message = response.choices[0].message

                if not message.tool_calls:
                    print(f"\n[Final Response]:\n{message.content or 'Done.'}")
                    return True

                messages.append(
                    {
                        "role": "assistant",
                        "content": message.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": tc.type,
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in message.tool_calls
                        ],
                    }
                )

                for tc in message.tool_calls:
                    func_name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments)
                    except Exception:
                        args = {}

                    print(f"\n[Step {step}] Tool Called: {func_name}")
                    print(f"  Arguments: {args}")

                    if func_name in TOOL_REGISTRY:
                        try:
                            tool_output = TOOL_REGISTRY[func_name](**args)
                        except Exception as exc:
                            tool_output = f"Error executing {func_name}: {exc}"
                    else:
                        tool_output = f"Error: Unknown tool '{func_name}'."

                    print(f"  Tool Output:\n{tool_output}")

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": func_name,
                            "content": str(tool_output),
                        }
                    )

            print(f"\n[Attempt {attempt}/{max_retries}] Reached step limit without completing the fix.")

        except Exception as exc:
            print(f"\n[Attempt {attempt}/{max_retries}] Error occurred: {exc}")

    print(f"\nCould not solve the bug within {max_retries} attempts.")
    return False


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================
if __name__ == "__main__":
    print("Simple Coding Agent (Groq LLM)")
    print("-" * 40)
    user_bug = input("Describe your bug: ").strip()
    if not user_bug:
        print("No bug description provided. Exiting.")
    else:
        fix_bug(user_bug, max_retries=MAX_RETRY_ATTEMPTS)
