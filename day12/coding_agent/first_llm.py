import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import BadRequestError, Groq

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


def replace_in_file(file_path: str, old_text: str, new_text: str) -> str:
    """
    Replace an exact block of text (single or multi-line) in a file with `new_text`.
    """
    path = Path(file_path)
    if not path.is_absolute():
        path = (_BASE_DIR / path).resolve()

    if not path.is_file():
        return f"Error: File '{file_path}' not found."

    if old_text == new_text:
        return "No changes made: `new_text` is identical to `old_text`."

    try:
        content = path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Error reading '{file_path}': {exc}"

    occurrences = content.count(old_text)
    if occurrences == 0:
        return (
            f"Error: Could not find exact `old_text` in {file_path}. "
            "Use `search_in_file` to copy the exact existing code."
        )
    if occurrences > 1:
        return (
            f"Error: `old_text` matched {occurrences} places in {file_path}. "
            "Include more surrounding lines so the match is unique."
        )

    updated_content = content.replace(old_text, new_text, 1)

    try:
        path.write_text(updated_content, encoding="utf-8")
    except Exception as exc:
        return f"Error writing '{file_path}': {exc}"

    return (
        f"Successfully updated {file_path}.\n"
        f"--- Old ---\n{old_text}\n"
        f"--- New ---\n{new_text}"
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
                        "description": "Optional file extension filter. Leave empty ('') first to see all files.",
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
                "Leave query empty to inspect the entire file."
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
            "name": "replace_in_file",
            "description": (
                "Replace an exact snippet of code (single or multi-line) in a file with corrected code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to modify (e.g. 'main.cpp').",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "The exact existing code snippet to replace (must match the file verbatim).",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "The replacement code snippet (must differ from old_text).",
                    },
                },
                "required": ["file_path", "old_text", "new_text"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "search_files": search_files,
    "search_in_file": search_in_file,
    "replace_in_file": replace_in_file,
}


# ============================================================================
# CODING AGENT LOOP
# ============================================================================
SYSTEM_PROMPT = (
    "You are a helpful coding agent that fixes bugs in source files.\n"
    "You have three tools:\n"
    "1. `search_files`: List files in the project. ALWAYS call this with `extension=\"\"` first so you don't miss files of other languages.\n"
    "2. `search_in_file`: Inspect a file with `file_path` (leave `query=\"\"` to read the whole file).\n"
    "3. `replace_in_file`: Replace an exact `old_text` block (single or multi-line) with `new_text`.\n\n"
    "Follow this workflow:\n"
    "- First, list all files using `search_files(directory='.', extension='')`.\n"
    "- Next, inspect the relevant file using `search_in_file`.\n"
    "- Then, apply the complete fix in one clean call to `replace_in_file`.\n"
    "- Never call `replace_in_file` with identical `old_text` and `new_text`.\n"
    "- Finally, explain clearly what bug was found and what was changed."
)


def fix_bug(bug_description: str, max_retries: int = MAX_RETRY_ATTEMPTS) -> bool:
    """
    Attempt to fix the described bug using Groq LLM and file tools.
    Retries up to `max_retries` attempts if an attempt fails or does not complete.
    Returns True if fixed, False otherwise.
    """
    client = get_groq_client()
    max_steps_per_attempt = 12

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
                try:
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        tools=TOOLS,
                        tool_choice="auto",
                    )
                except BadRequestError as exc:
                    print(f"\n[Step {step}] Tool schema error (recovering): {exc}")
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your last tool call failed validation: {exc}\n"
                                "Check the exact parameter names in the tool schema and try again."
                            ),
                        }
                    )
                    continue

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