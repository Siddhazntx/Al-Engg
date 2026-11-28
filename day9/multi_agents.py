import ast
import json
import math
import operator
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

# ============================================================================
# ENVIRONMENT & CLIENT SETUP
# ============================================================================
_CURRENT_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=_CURRENT_DIR / ".env")
load_dotenv()

GROQ_API_KEY = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("tavily_api_key") or os.getenv("TAVILY_API_KEY")

MODEL_NAME = "openai/gpt-oss-120b"
NOTES_FILE_PATH = _CURRENT_DIR / "manager_notes.txt"

_client: Optional[Groq] = None


def get_groq_client() -> Groq:
    """Return an initialized Groq client, reading the API key from env if needed."""
    global _client
    if _client is None:
        key = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing 'groq_api_key' in .env file.")
        _client = Groq(api_key=key)
    return _client


# ============================================================================
# TOKEN USAGE TRACKER
# ============================================================================
@dataclass
class TokenUsage:
    """Tracks prompt, completion, and total tokens across LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

    def add_from_response(self, usage: Any) -> None:
        self.llm_calls += 1
        if usage is None:
            return
        self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
        self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        self.total_tokens += getattr(usage, "total_tokens", 0) or 0

    def merge(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.llm_calls += other.llm_calls

    def summary_str(self) -> str:
        return (
            f"calls={self.llm_calls}, "
            f"prompt={self.prompt_tokens}, "
            f"completion={self.completion_tokens}, "
            f"total={self.total_tokens}"
        )


# ============================================================================
# SHARED PYTHON TOOLS (WEB SEARCH & CALCULATOR)
# ============================================================================
def web_search(query: str) -> str:
    """Search the web using Tavily API and return an answer plus top snippets."""
    api_key = TAVILY_API_KEY or os.getenv("tavily_api_key") or os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Error: 'tavily_api_key' not found in .env file."

    try:
        try:
            from tavily import TavilyClient

            tavily = TavilyClient(api_key=api_key)
            response = tavily.search(query=query, search_depth="basic", include_answer=True)
        except ImportError:
            import httpx

            resp = httpx.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "basic",
                    "include_answer": True,
                },
                timeout=30.0,
            )
            if resp.status_code != 200:
                return f"Tavily API error {resp.status_code}: {resp.text}"
            response = resp.json()

        output: List[str] = []
        if response.get("answer"):
            output.append(f"Direct Answer: {response['answer']}")

        results = response.get("results", [])
        if results:
            output.append("Web Results:")
            for idx, item in enumerate(results[:5], start=1):
                title = item.get("title", "No Title")
                content = item.get("content", "")
                url = item.get("url", "")
                output.append(f"{idx}. {title}\n   {content}\n   Source: {url}")

        return "\n".join(output) if output else "No relevant search results found."
    except Exception as exc:
        return f"Error during web search: {exc}"


_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCTIONS: Dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "pi": math.pi,
    "e": math.e,
}


def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression string (e.g. '2*2', '(10+5)/3')."""
    try:
        node = ast.parse(expression.strip(), mode="eval")

        def _eval(sub_node: Any) -> Any:
            if isinstance(sub_node, ast.Expression):
                return _eval(sub_node.body)
            if isinstance(sub_node, ast.Constant) and isinstance(sub_node.value, (int, float)):
                return sub_node.value
            if isinstance(sub_node, ast.BinOp):
                op_type = type(sub_node.op)
                if op_type in _SAFE_OPERATORS:
                    return _SAFE_OPERATORS[op_type](_eval(sub_node.left), _eval(sub_node.right))
                raise ValueError(f"Unsupported operator: {op_type.__name__}")
            if isinstance(sub_node, ast.UnaryOp):
                op_type = type(sub_node.op)
                if op_type in _SAFE_OPERATORS:
                    return _SAFE_OPERATORS[op_type](_eval(sub_node.operand))
                raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
            if isinstance(sub_node, ast.Call):
                if isinstance(sub_node.func, ast.Name) and sub_node.func.id in _SAFE_FUNCTIONS:
                    func = _SAFE_FUNCTIONS[sub_node.func.id]
                    args = [_eval(arg) for arg in sub_node.args]
                    return func(*args)
                raise ValueError("Unsupported function call.")
            if isinstance(sub_node, ast.Name) and sub_node.id in _SAFE_FUNCTIONS:
                return _SAFE_FUNCTIONS[sub_node.id]
            raise TypeError(f"Unsupported syntax: {type(sub_node).__name__}")

        return str(_eval(node))
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as exc:
        return f"Error calculating '{expression}': {exc}"


# ============================================================================
# TOOL SCHEMAS (STANDARD GROQ / OPENAI FORMAT)
# ============================================================================
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web using Tavily for up-to-date facts, statistics, or news.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string.",
                }
            },
            "required": ["query"],
        },
    },
}

MATH_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate a mathematical expression string (e.g. '2*2', '124500000 / 207700000 * 100').",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate.",
                }
            },
            "required": ["expression"],
        },
    },
}

ALL_TOOLS = [SEARCH_TOOL, MATH_TOOL]

TOOL_FUNCTIONS = {
    "web_search": web_search,
    "calculate": calculate,
}


# ============================================================================
# SHARED TOOL-CALLING LOOP HELPER
# ============================================================================
def _run_tool_loop(
    system_prompt: str,
    user_prompt: str,
    tools: List[Dict[str, Any]],
    tool_registry: Dict[str, Any],
    max_attempts: int = 5,
    agent_label: str = "Agent",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute an LLM conversation with automatic tool calling up to `max_attempts` turns.
    If `max_attempts` is exceeded, returns an exhausted status message.
    """
    client = get_groq_client()
    usage = TokenUsage()
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        usage.add_from_response(response.usage)
        message = response.choices[0].message

        if not message.tool_calls:
            return {
                "answer": message.content or "No response generated.",
                "usage": usage,
                "attempts": attempt,
                "exhausted": False,
            }

        # Record assistant message with tool_calls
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

        # Execute each requested tool
        for tc in message.tool_calls:
            func_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}

            if verbose:
                print(f"  [{agent_label} | Attempt {attempt}/{max_attempts}] -> {func_name}({args})")

            if func_name in tool_registry:
                try:
                    result = tool_registry[func_name](**args)
                except Exception as exc:
                    result = f"Error executing {func_name}: {exc}"
            else:
                result = f"Error: Unknown tool '{func_name}'."

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": func_name,
                    "content": str(result),
                }
            )

    return {
        "answer": f"Can't do it now (exhausted max {max_attempts} attempts).",
        "usage": usage,
        "attempts": max_attempts,
        "exhausted": True,
    }


# ============================================================================
# PART 1: SINGLE-AGENT SYSTEM
# ============================================================================
SINGLE_AGENT_SYSTEM_PROMPT = (
    "You are a capable single AI agent with access to two tools:\n"
    "1. 'web_search': Use this to search the web for real-time or factual data.\n"
    "2. 'calculate': Use this to evaluate mathematical expressions accurately.\n"
    "Decide which tool(s) to call and how many times as needed. "
    "Once you have all required information, provide a clear final answer."
)


def ask_llm(user_query: str, max_attempts: int = 5, verbose: bool = True) -> Dict[str, Any]:
    """
    Single-agent system: one LLM with access to both web_search and calculate tools.
    Enforces a maximum of `max_attempts` (default 5) LLM turns.
    """
    if verbose:
        print("\n" + "=" * 70)
        print("[SINGLE-AGENT SYSTEM] Starting...")
        print(f"Query: {user_query}")
        print("=" * 70)

    return _run_tool_loop(
        system_prompt=SINGLE_AGENT_SYSTEM_PROMPT,
        user_prompt=user_query,
        tools=ALL_TOOLS,
        tool_registry=TOOL_FUNCTIONS,
        max_attempts=max_attempts,
        agent_label="SingleAgent",
        verbose=verbose,
    )


# ============================================================================
# PART 2: MULTI-AGENT SYSTEM (WITHOUT LANGGRAPH)
# ============================================================================
SEARCH_AGENT_SYSTEM_PROMPT = (
    "You are the Web Search Specialist Agent. Your ONLY capability is searching the web "
    "using the 'web_search' tool. Find accurate, up-to-date facts and numbers requested "
    "by the manager and return a concise, well-sourced summary."
)

MATH_AGENT_SYSTEM_PROMPT = (
    "You are the Math Specialist Agent. Your ONLY capability is performing mathematical "
    "calculations using the 'calculate' tool. Always use the 'calculate' tool for every "
    "arithmetic or mathematical step and return the exact numerical results clearly."
)

MANAGER_AGENT_SYSTEM_PROMPT = (
    "You are the Manager Agent orchestrating a team of two specialist helper LLMs:\n"
    "1. 'ask_search_llm': Delegate any web research or fact-finding tasks to this specialist.\n"
    "2. 'ask_math_llm': Delegate any arithmetic or mathematical calculation tasks to this specialist.\n"
    "You do NOT perform searches or calculations yourself. Break down complex user requests "
    "into clear sub-tasks, delegate them to the appropriate helper LLM(s) as many times as needed, "
    "review their responses, and synthesize a clear, accurate final answer for the user."
)


def ask_search_llm(task: str, max_attempts: int = 5, verbose: bool = True) -> Dict[str, Any]:
    """Helper LLM #1: Has access ONLY to the web_search tool."""
    return _run_tool_loop(
        system_prompt=SEARCH_AGENT_SYSTEM_PROMPT,
        user_prompt=task,
        tools=[SEARCH_TOOL],
        tool_registry={"web_search": web_search},
        max_attempts=max_attempts,
        agent_label="SearchLLM",
        verbose=verbose,
    )


def ask_math_llm(task: str, max_attempts: int = 5, verbose: bool = True) -> Dict[str, Any]:
    """Helper LLM #2: Has access ONLY to the calculate tool."""
    return _run_tool_loop(
        system_prompt=MATH_AGENT_SYSTEM_PROMPT,
        user_prompt=task,
        tools=[MATH_TOOL],
        tool_registry={"calculate": calculate},
        max_attempts=max_attempts,
        agent_label="MathLLM",
        verbose=verbose,
    )


# Manager's delegation tool schemas
MANAGER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ask_search_llm",
            "description": "Delegate a web search / fact-finding sub-task to the Search Specialist LLM.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Clear instruction describing what information to search for.",
                    }
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_math_llm",
            "description": "Delegate a mathematical calculation sub-task to the Math Specialist LLM.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Clear instruction with the numbers and calculation to perform.",
                    }
                },
                "required": ["task"],
            },
        },
    },
]


def _init_notes_file(notes_path: Path, user_query: str) -> None:
    """Initialize/reset the manager's notes file for a new query."""
    header = (
        f"MANAGER AGENT NOTES\n"
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n"
        f"User Query: {user_query}\n"
        f"{'=' * 60}\n\n"
    )
    notes_path.write_text(header, encoding="utf-8")


def _append_note(notes_path: Path, step: int, helper_name: str, task: str, response_text: str, usage: TokenUsage) -> None:
    """Append a helper LLM's response and token usage to the manager's notes file."""
    entry = (
        f"[Step {step}] Helper: {helper_name}\n"
        f"Task: {task}\n"
        f"Token Usage: {usage.summary_str()}\n"
        f"Response:\n{response_text}\n"
        f"{'-' * 60}\n\n"
    )
    with notes_path.open("a", encoding="utf-8") as f:
        f.write(entry)


def ask_manager_llm(
    user_query: str,
    notes_path: Path = NOTES_FILE_PATH,
    max_attempts: int = 8,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Manager LLM: Orchestrates `ask_search_llm` and `ask_math_llm`,
    logs all helper responses to `notes_path`, and aggregates token usage.
    """
    if verbose:
        print("\n" + "=" * 70)
        print("[MULTI-AGENT SYSTEM] Starting...")
        print(f"Query: {user_query}")
        print(f"Notes File: {notes_path}")
        print("=" * 70)

    _init_notes_file(notes_path, user_query)

    client = get_groq_client()
    manager_usage = TokenUsage()
    search_usage = TokenUsage()
    math_usage = TokenUsage()

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": MANAGER_AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    note_step = 0

    for attempt in range(1, max_attempts + 1):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=MANAGER_TOOLS,
            tool_choice="auto",
        )
        manager_usage.add_from_response(response.usage)
        message = response.choices[0].message

        if not message.tool_calls:
            final_answer = message.content or "No response generated."
            with notes_path.open("a", encoding="utf-8") as f:
                f.write(f"[FINAL MANAGER ANSWER]\n{final_answer}\n")

            total_usage = TokenUsage()
            total_usage.merge(manager_usage)
            total_usage.merge(search_usage)
            total_usage.merge(math_usage)

            return {
                "answer": final_answer,
                "usage": total_usage,
                "breakdown": {
                    "manager": manager_usage,
                    "search": search_usage,
                    "math": math_usage,
                },
                "notes_file": str(notes_path),
                "attempts": attempt,
                "exhausted": False,
            }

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
            helper_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {"task": tc.function.arguments}

            task_str = args.get("task", "")
            note_step += 1

            if verbose:
                print(f"  [ManagerLLM | Attempt {attempt}/{max_attempts}] Delegating to {helper_name}: {task_str}")

            if helper_name == "ask_search_llm":
                helper_res = ask_search_llm(task_str, max_attempts=5, verbose=verbose)
                search_usage.merge(helper_res["usage"])
            elif helper_name == "ask_math_llm":
                helper_res = ask_math_llm(task_str, max_attempts=5, verbose=verbose)
                math_usage.merge(helper_res["usage"])
            else:
                helper_res = {
                    "answer": f"Error: Unknown helper '{helper_name}'.",
                    "usage": TokenUsage(),
                }

            helper_answer = helper_res["answer"]
            _append_note(notes_path, note_step, helper_name, task_str, helper_answer, helper_res["usage"])

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": helper_name,
                    "content": helper_answer,
                }
            )

    total_usage = TokenUsage()
    total_usage.merge(manager_usage)
    total_usage.merge(search_usage)
    total_usage.merge(math_usage)

    return {
        "answer": f"Can't do it now (exhausted max {max_attempts} attempts).",
        "usage": total_usage,
        "breakdown": {
            "manager": manager_usage,
            "search": search_usage,
            "math": math_usage,
        },
        "notes_file": str(notes_path),
        "attempts": max_attempts,
        "exhausted": True,
    }


# ============================================================================
# COMPARISON & TEST RUNNER
# ============================================================================
COMPLEX_TEST_QUERY = (
    "Find the latest approximate population of Japan and Germany, "
    "calculate their combined total population, and then calculate what "
    "percentage of that combined population lives in Japan."
)


def compare_systems(query: str = COMPLEX_TEST_QUERY) -> None:
    """Run both Single-Agent and Multi-Agent systems on the same query and compare token usage."""
    single_result = ask_llm(query, max_attempts=5, verbose=True)
    print(f"\n[Single-Agent Final Answer]:\n{single_result['answer']}")
    print(f"[Single-Agent Token Usage]: {single_result['usage'].summary_str()}")

    multi_result = ask_manager_llm(query, notes_path=NOTES_FILE_PATH, max_attempts=8, verbose=True)
    print(f"\n[Multi-Agent Final Answer]:\n{multi_result['answer']}")
    print(f"[Multi-Agent Notes Saved To]: {multi_result['notes_file']}")

    b = multi_result["breakdown"]
    print("\n[Multi-Agent Token Breakdown]:")
    print(f"  - Manager LLM : {b['manager'].summary_str()}")
    print(f"  - Search LLM  : {b['search'].summary_str()}")
    print(f"  - Math LLM    : {b['math'].summary_str()}")
    print(f"  - Combined    : {multi_result['usage'].summary_str()}")

    # Comparison summary
    s_tok = single_result["usage"].total_tokens
    m_tok = multi_result["usage"].total_tokens
    diff = m_tok - s_tok

    print("\n" + "=" * 70)
    print("TOKEN USAGE COMPARISON")
    print("=" * 70)
    print(f"Single-Agent Total Tokens : {s_tok} (LLM calls: {single_result['usage'].llm_calls})")
    print(f"Multi-Agent Total Tokens  : {m_tok} (LLM calls: {multi_result['usage'].llm_calls})")
    if m_tok > s_tok:
        pct = ((m_tok - s_tok) / s_tok * 100) if s_tok else 0.0
        print(f"Result: Multi-Agent system used MORE tokens (+{diff} tokens, +{pct:.1f}%).")
    elif s_tok > m_tok:
        pct = ((s_tok - m_tok) / m_tok * 100) if m_tok else 0.0
        print(f"Result: Single-Agent system used MORE tokens (+{-diff} tokens, +{pct:.1f}%).")
    else:
        print("Result: Both systems used the exact same number of tokens.")
    print("=" * 70)


if __name__ == "__main__":
    compare_systems(COMPLEX_TEST_QUERY)
