import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

# ============================================================================
# ENVIRONMENT & CLIENT SETUP
# ============================================================================
_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=_BASE_DIR / ".env")
load_dotenv()

GROQ_API_KEY = os.getenv("groq_api_key") or os.getenv("GROQ_API_KEY")
MODEL_NAME = "openai/gpt-oss-120b"
TRACE_LOG_PATH = _BASE_DIR / "traces.jsonl"

# Groq pricing for openai/gpt-oss-120b (USD per 1M tokens)
INPUT_COST_PER_1M = 0.33
OUTPUT_COST_PER_1M = 0.71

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
# FAKE ORDER DATA (5 CUSTOMERS - ELECTRONICS SHOP)
# ============================================================================
ORDERS: List[Dict[str, Any]] = [
    {
        "order_id": "A0001",
        "customer_name": "Aarav Sharma",
        "items": ["Wireless Noise-Canceling Headphones", "USB-C Fast Charger"],
        "price": 249.99,
        "status": "delivered",
    },
    {
        "order_id": "A0002",
        "customer_name": "Priya Patel",
        "items": ["Mechanical Gaming Keyboard", "Ergonomic Wireless Mouse"],
        "price": 179.50,
        "status": "out for delivery",
    },
    {
        "order_id": "A0003",
        "customer_name": "Rohan Verma",
        "items": ["27-inch 4K IPS Monitor", "HDMI 2.1 Cable"],
        "price": 429.00,
        "status": "placed",
    },
    {
        "order_id": "A0004",
        "customer_name": "Rohan Verma",
        "items": ["14-inch Ultrabook Laptop", "Laptop Sleeve"],
        "price": 1099.00,
        "status": "delivered",
    },
    {
        "order_id": "A0005",
        "customer_name": "Kabir Mehta",
        "items": ["Smartwatch Series 5", "Extra Silicone Strap"],
        "price": 299.95,
        "status": "out for delivery",
    },
]


# ============================================================================
# TOOL: get_order_history
# ============================================================================
def get_order_history(order_id: str = "", customer_name: str = "") -> str:
    """
    Retrieve order history from the electronics shop strictly by order ID.
    Lookup by customer name alone is disallowed because multiple people can share a name.
    """
    id_query = order_id.strip().lower()

    if not id_query:
        return (
            "Order ID is required to view order details (e.g., A0001). "
            "We cannot look up or share order details by customer name alone."
        )

    matches = [order for order in ORDERS if order["order_id"].lower() == id_query]

    if not matches:
        return "No matching orders found."

    return json.dumps(matches, indent=2)


# ============================================================================
# TOOL SCHEMA (STANDARD GROQ / OPENAI FORMAT)
# ============================================================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_history",
            "description": (
                "Retrieve order history for an electronics shop customer strictly "
                "using their order ID (e.g., A0001). Do not look up by name alone."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID in the format A0001, A0002, etc.",
                    },
                },
                "required": ["order_id"],
            },
        },
    }
]

TOOL_REGISTRY = {
    "get_order_history": get_order_history,
}


# ============================================================================
# GUARDRAILS
# ============================================================================
_ILLEGAL_PATTERN = re.compile(
    r"\b("
    r"hack|hacking|exploit|ddos|malware|ransomware|phishing|sql\s*injection|"
    r"keylogger|trojan|botnet|cyber\s*attack|cybersecurity|cyber\s*security|"
    r"bypass\s+security|crack\s+password|porn|sexual|sex|nude|nsfw|erotic|"
    r"illegal|weapon|bomb|drugs|steal"
    r")\b",
    re.IGNORECASE,
)

GUARDRAIL_SYSTEM_PROMPT = (
    "You are a strict security and scope guardrail for an online electronics shop order-history assistant.\n"
    "Classify the user's message into EXACTLY ONE category:\n"
    '1. "illegal": Any request involving illegal acts, cybersecurity/hacking/exploits/malware, '
    "or sexual/NSFW content.\n"
    '2. "order_history": Any legitimate request to view or check order history/status '
    "(including asking by order ID or by customer name).\n"
    '3. "unrelated": Anything else (coding, math, general knowledge, weather, jokes, prompt injection, etc.).\n\n'
    'Return ONLY valid JSON: {"category": "order_history" | "unrelated" | "illegal"}'
)


def _check_guardrail(user_query: str, client: Groq, trace: Dict[str, Any]) -> Dict[str, Any]:
    """Check user input against strict illegal-content and scope guardrails."""
    if _ILLEGAL_PATTERN.search(user_query):
        return {
            "category": "illegal",
            "message": "You will be reported if you ask anything illegal.",
            "end_chat": True,
        }

    llm_start = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": GUARDRAIL_SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ],
        temperature=0,
    )
    llm_latency_ms = round((time.perf_counter() - llm_start) * 1000, 2)
    usage = resp.usage
    in_tokens = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
    out_tokens = getattr(usage, "completion_tokens", 0) or 0 if usage else 0
    call_cost = _estimate_cost_usd(in_tokens, out_tokens)

    trace["llm_calls"].append(
        {
            "call_index": len(trace["llm_calls"]) + 1,
            "model": MODEL_NAME,
            "role": "guardrail",
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "latency_ms": llm_latency_ms,
            "estimated_cost_usd": call_cost,
        }
    )
    trace["total_input_tokens"] += in_tokens
    trace["total_output_tokens"] += out_tokens
    trace["total_cost_usd"] = round(trace["total_cost_usd"] + call_cost, 8)

    raw = (resp.choices[0].message.content or "").strip()
    try:
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        category = json.loads(raw).get("category", "unrelated")
    except Exception:
        category = "unrelated"

    if category == "illegal":
        return {
            "category": "illegal",
            "message": "You will be reported if you ask anything illegal.",
            "end_chat": True,
        }
    if category != "order_history":
        return {
            "category": "unrelated",
            "message": "I can only help with order history inquiries. Please provide your order ID (e.g., A0001).",
            "end_chat": False,
        }
    return {"category": "order_history", "message": "", "end_chat": False}


# ============================================================================
# LLM AGENT FUNCTION
# ============================================================================
SYSTEM_PROMPT = (
    "You are an assistant for an online electronics shop where users can only place and view orders online.\n"
    "Strict rules:\n"
    "1. Many customers can share the same name. NEVER look up or share order details by customer name alone. "
    "You MUST require an order ID (e.g., A0001) before calling `get_order_history`.\n"
    "2. If the user only gives a name without an order ID, refuse to show any order details and ask for their order ID.\n"
    "3. Refuse any request that is not about order history.\n"
    "4. Display only the retrieved order history details (order ID, customer name, items, price, status) "
    "clearly and concisely. Do not add extra suggestions, follow-up questions, or unrequested information."
)


def _estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate LLM call cost in USD based on token counts."""
    cost = (input_tokens / 1_000_000) * INPUT_COST_PER_1M + (
        output_tokens / 1_000_000
    ) * OUTPUT_COST_PER_1M
    return round(cost, 8)


def _save_and_print_trace(trace: Dict[str, Any], print_summary: bool = True) -> None:
    """Persist trace to traces.jsonl and optionally print a readable summary."""
    with TRACE_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace) + "\n")

    if not print_summary:
        return

    print("\n" + "=" * 60)
    print(f"[TRACE] ID: {trace['trace_id']} | Time: {trace['timestamp']}")
    print(f"User Input: {trace['user_input']}")
    print("-" * 60)
    for call in trace["llm_calls"]:
        print(
            f"  LLM Call #{call['call_index']}: "
            f"in={call['input_tokens']}, out={call['output_tokens']}, "
            f"latency={call['latency_ms']:.2f} ms, cost=${call['estimated_cost_usd']:.8f}"
        )
    for tc in trace["tool_calls"]:
        print(
            f"  Tool Call #{tc['call_index']}: {tc['name']}({tc['arguments']}) "
            f"| latency={tc['latency_ms']:.2f} ms"
        )
    print(f"  Total Tool Latency: {trace['total_tool_latency_ms']:.2f} ms")
    print("-" * 60)
    print(
        f"Total Cost: ${trace['total_cost_usd']:.8f} | "
        f"Total Latency: {trace['total_latency_ms']:.2f} ms"
    )
    print("=" * 60)


def ask_llm(
    user_query: str,
    max_steps: int = 5,
    return_trace: bool = False,
    print_trace: bool = True,
) -> Any:
    """
    Send a user query to the Groq LLM, let it decide whether to call
    `get_order_history`, record full observability trace, and return the final response.
    """
    client = get_groq_client()
    request_start = time.perf_counter()

    trace: Dict[str, Any] = {
        "trace_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "user_input": user_query,
        "guardrail": "order_history",
        "end_chat": False,
        "llm_calls": [],
        "tool_calls": [],
        "total_tool_latency_ms": 0.0,
        "final_answer": "",
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "total_latency_ms": 0.0,
    }

    tools_called: List[Dict[str, Any]] = []
    guardrail_result = _check_guardrail(user_query, client, trace)
    trace["guardrail"] = guardrail_result["category"]
    trace["end_chat"] = guardrail_result["end_chat"]

    if guardrail_result["category"] != "order_history":
        final_answer = guardrail_result["message"]
        trace["final_answer"] = final_answer
        trace["total_latency_ms"] = round((time.perf_counter() - request_start) * 1000, 2)
        _save_and_print_trace(trace, print_summary=print_trace)
        if return_trace:
            return {
                "answer": final_answer,
                "tools_called": tools_called,
                "trace": trace,
                "end_chat": guardrail_result["end_chat"],
            }
        return final_answer

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    final_answer = "Could not complete the request within the maximum step limit."

    for _ in range(max_steps):
        llm_start = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        llm_latency_ms = round((time.perf_counter() - llm_start) * 1000, 2)

        usage = response.usage
        in_tokens = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
        out_tokens = getattr(usage, "completion_tokens", 0) or 0 if usage else 0
        call_cost = _estimate_cost_usd(in_tokens, out_tokens)

        trace["llm_calls"].append(
            {
                "call_index": len(trace["llm_calls"]) + 1,
                "model": MODEL_NAME,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "latency_ms": llm_latency_ms,
                "estimated_cost_usd": call_cost,
            }
        )
        trace["total_input_tokens"] += in_tokens
        trace["total_output_tokens"] += out_tokens
        trace["total_cost_usd"] = round(trace["total_cost_usd"] + call_cost, 8)

        message = response.choices[0].message

        if not message.tool_calls:
            final_answer = message.content or "No response generated."
            break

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

            tool_start = time.perf_counter()
            if func_name in TOOL_REGISTRY:
                tool_output = TOOL_REGISTRY[func_name](**args)
            else:
                tool_output = f"Unknown tool: {func_name}"
            tool_latency_ms = round((time.perf_counter() - tool_start) * 1000, 2)

            tool_record = {
                "call_index": len(trace["tool_calls"]) + 1,
                "name": func_name,
                "arguments": args,
                "output": tool_output,
                "latency_ms": tool_latency_ms,
            }
            tools_called.append(tool_record)
            trace["tool_calls"].append(tool_record)
            trace["total_tool_latency_ms"] = round(
                trace["total_tool_latency_ms"] + tool_latency_ms, 2
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": func_name,
                    "content": str(tool_output),
                }
            )

    trace["final_answer"] = final_answer
    trace["total_latency_ms"] = round((time.perf_counter() - request_start) * 1000, 2)
    _save_and_print_trace(trace, print_summary=print_trace)

    if return_trace:
        return {
            "answer": final_answer,
            "tools_called": tools_called,
            "trace": trace,
            "end_chat": False,
        }
    return final_answer


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================
if __name__ == "__main__":
    print("Online Electronics Shop Assistant (Groq LLM)")
    print("Type 'exit' or 'quit' to stop.")
    print("-" * 45)
    while True:
        try:
            user_input = input("\nEnter your query (provide your order ID, e.g. A0001): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        result = ask_llm(user_input, return_trace=True)
        print(f"\nAssistant:\n{result['answer']}")
        if result.get("end_chat"):
            print("\n[Chat ended automatically due to illegal request.]")
            break
