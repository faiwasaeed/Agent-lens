from openai import OpenAI
from ollama import chat
from ddgs import DDGS
from pydantic import BaseModel
from typing import List
import json


# ─── Pydantic Schemas ───────────────────────────────────────────────────────

class ModelRec(BaseModel):
    model_name: str
    provider: str
    role: str
    use_case: str
    cost_level: str   # free | low | medium | high
    privacy: str      # local | cloud


class FinalResponse(BaseModel):
    workflow: str
    architecture: str
    models: List[ModelRec]


# ─── Web Search Tool ────────────────────────────────────────────────────────

def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo and return formatted results."""
    print(f"  🌐 Searching: {query}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        formatted = []
        for r in results:
            formatted.append(f"Title: {r['title']}\nSnippet: {r['body']}\nURL: {r['href']}")
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search failed: {e}"


# ─── Tool Definition (OpenAI function-calling format) ───────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for latest information about LLMs, AI models, benchmarks, and pricing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up."
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# ─── Agentic Tool Loop ──────────────────────────────────────────────────────

def run_planner_with_search(client: OpenAI, model: str, user_query: str) -> str:
    """
    Runs an agentic loop:
    1. Send prompt to Ollama with tool definitions
    2. If model calls web_search → execute it → feed result back
    3. Repeat until model returns a final text response
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert AI system planner. "
                "Use the web_search tool to find the latest LLMs, benchmarks, and pricing. "
                "Search at least 2-3 times for thorough research before giving your final plan."
            )
        },
        {
            "role": "user",
            "content": (
                f"Analyze this agentic AI workflow request:\n{user_query}\n\n"
                "Search the web for the latest available LLMs (2024-2025), their strengths, "
                "and pricing. Then return:\n"
                "- Workflow name\n"
                "- Required agent roles\n"
                "- Reasoning complexity\n"
                "- Local vs cloud preference\n"
                "- Best LLM candidates per role with justification"
            )
        }
    ]

    iteration = 0
    max_iterations = 6  # prevent infinite loops

    while iteration < max_iterations:
        iteration += 1
        print(f"  🔄 Agent iteration {iteration}...")

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        choice = response.choices[0]
        msg = choice.message

        # Append assistant message to history
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            **({"tool_calls": [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                } for tc in msg.tool_calls
            ]} if msg.tool_calls else {})
        })

        # If no tool calls → model is done, return final text
        if not msg.tool_calls:
            return msg.content or ""

        # Execute each tool call and feed results back
        for tool_call in msg.tool_calls:
            if tool_call.function.name == "web_search":
                args = json.loads(tool_call.function.arguments)
                search_result = web_search(args["query"])

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": search_result
                })

    return "Max iterations reached. Using last known response."


# ─── Config ─────────────────────────────────────────────────────────────────

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

PLANNER_MODEL = "qwen3-coder-next:cloud "   # tool-calling capable model
STRUCT_MODEL  = "llama3.1:8b"     # structured JSON generation


# ─── Main ───────────────────────────────────────────────────────────────────

user_query = input("Describe your agentic AI workflow: ").strip()
if not user_query:
    user_query = "Build an agentic AI coding assistant that can write, run, and debug code"

# ── Step 1: Planner with live web search ────────────────────────────────────
print("\n🔍 Step 1: Planning with live web search...\n")
plan_text = run_planner_with_search(client, PLANNER_MODEL, user_query)

print("\n── Plan ────────────────────────────────")
print(plan_text)

# ── Step 2: Structured JSON via ollama.chat ──────────────────────────────────
print("\n🧠 Step 2: Generating structured recommendation...\n")

struct_response = chat(
    model=STRUCT_MODEL,
    messages=[
        {
            "role": "user",
            "content": (
                "Based on this agentic AI plan researched from the web:\n\n"
                f"{plan_text}\n\n"
                "Recommend the best LLMs for each role in the workflow.\n"
                "Include both local (Ollama) and cloud options.\n"
                "Return valid JSON only — no explanation, no markdown."
            ),
        }
    ],
    format=FinalResponse.model_json_schema(),
)

raw_json = struct_response.message.content
print("── Raw JSON ────────────────────────────")
print(raw_json)

# ── Step 3: Parse & display ──────────────────────────────────────────────────
print("\n✅ Step 3: Parsed Pydantic object\n")

result = FinalResponse.model_validate_json(raw_json)

print(f"Workflow    : {result.workflow}")
print(f"Architecture: {result.architecture}")
print(f"\nModels ({len(result.models)}):")
for m in result.models:
    badge = "🏠 local" if m.privacy == "local" else "☁️  cloud"
    print(f"  [{badge}] {m.model_name} ({m.provider})")
    print(f"           role={m.role} | use_case={m.use_case} | cost={m.cost_level}")

print("\n── Full JSON ───────────────────────────")
print(result.model_dump_json(indent=2))
