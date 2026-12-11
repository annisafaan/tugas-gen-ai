# backend/agent.py
import json
import os
from typing import TypedDict, Annotated
import operator
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from backend.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools: calculator, python_repl, web_search, get_datetime, and save_note.

Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code generation
- web_search: for current events or facts you are uncertain about
- get_datetime: when the current time is needed
- save_note: to record important findings mid-task

Think step by step. Always verify numerical results with the calculator. When done, give a clear, complete final answer."""

MAX_ITERATIONS = 15


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    iteration: int
    session_id: str


def make_agent(model: str = "qwen2.5:3b") -> tuple:
    """Build and compile the LangGraph ReAct agent. Returns (app, checkpointer)."""
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
        base_url=os.environ.get("OPENAI_API_BASE", "http://localhost:11434/v1"),
    )

    # ── Nodes ─────────────────────────────────────────────────────────────────
    def llm_node(state: AgentState) -> dict:
        """Call Ollama LLM with tool definitions."""
        oai_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in state["messages"]:
            role = m["role"]
            content = m["content"]
            if isinstance(content, str):
                oai_messages.append({"role": role, "content": content})
            elif isinstance(content, list):
                # Convert internal content blocks to OpenAI tool_calls / tool messages
                if role == "assistant":
                    texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
                    tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                    msg_dict: dict = {"role": "assistant", "content": "\n".join(texts) if texts else None}
                    if tool_uses:
                        msg_dict["tool_calls"] = [
                            {
                                "id": tu["id"],
                                "type": "function",
                                "function": {
                                    "name": tu["name"],
                                    "arguments": json.dumps(tu["input"]),
                                },
                            }
                            for tu in tool_uses
                        ]
                    oai_messages.append(msg_dict)
                elif role == "user":
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            oai_messages.append({
                                "role": "tool",
                                "tool_call_id": b["tool_use_id"],
                                "content": str(b["content"]),
                            })

        response = client.chat.completions.create(
            model=model,
            max_tokens=2048,
            tools=TOOL_SCHEMAS,
            messages=oai_messages,
        )
        msg = response.choices[0].message

        # Convert to unified message format used by the graph & SSE streamer
        content_blocks = []
        if msg.content:
            content_blocks.append({"type": "text", "text": msg.content})
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    parsed_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    parsed_args = {}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": parsed_args,
                })

        return {
            "messages": [{"role": "assistant", "content": content_blocks}],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        """Execute all tool calls requested by the LLM."""
        last_msg = state["messages"][-1]
        content = last_msg["content"]
        tool_results = []

        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                fn_name = block["name"]
                fn_args = dict(block["input"])
                # Inject session_id for save_note
                if fn_name == "save_note":
                    fn_args["session_id"] = state.get("session_id", "default")
                fn = TOOL_FUNCTIONS.get(fn_name)
                result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": str(result),
                })

        return {"messages": [{"role": "user", "content": tool_results}]}

    # ── Routing ───────────────────────────────────────────────────────────────
    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        content = last.get("content", [])
        if isinstance(content, list):
            has_tools = any(
                isinstance(b, dict) and b.get("type") == "tool_use"
                for b in content
            )
            return "tools" if has_tools else END
        return END

    # ── Graph ─────────────────────────────────────────────────────────────────
    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    return app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    """Extract the last text-only assistant message as the final answer."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    """Extract tool call records for display in the UI."""
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for block in (msg.get("content") or []):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append({
                    "tool": block["name"],
                    "input": block["input"],
                })
    return calls
