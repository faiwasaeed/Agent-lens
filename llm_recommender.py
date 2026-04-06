from openai import OpenAI
from ollama import chat
from pydantic import BaseModel
from typing import List


class ModelRec(BaseModel):
    model_name: str
    provider: str
    role: str
    use_case: str
    cost_level: str
    privacy: str


class FinalResponse(BaseModel):
    workflow: str
    architecture: str
    models: List[ModelRec]


client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

PLANNER_MODEL = "llama3.1:8b"
STRUCT_MODEL = "llama3.1:8b"

user_query = input("Describe your agentic AI workflow: ").strip()
if not user_query:
    user_query = "Build an agentic AI coding assistant"

print("\n🔍 Step 1: Planning...\n")

planner_response = client.chat.completions.create(
    model=PLANNER_MODEL,
    messages=[
        {
            "role": "user",
            "content": (
                "You are an AI system planner.\n\n"
                f"Analyze this agentic AI request:\n{user_query}\n\n"
                "Return:\n"
                "- Workflow name\n"
                "- Required agent roles (planner, coder, tool-user, critic, etc.)\n"
                "- Reasoning complexity (low / medium / high)\n"
                "- Whether local or cloud models are preferred and why\n"
                "- Best LLM candidates for each role\n\n"
                "Be concise and factual."
            ),
        }
    ],
)

plan_text = planner_response.choices[0].message.content
print("── Plan ────────────────────────────────")
print(plan_text)

print("\n🧠 Step 2: Generating structured recommendation...\n")

struct_response = chat(
    model=STRUCT_MODEL,
    messages=[
        {
            "role": "user",
            "content": (
                "Based on this agentic AI plan:\n\n"
                f"{plan_text}\n\n"
                "Recommend the best LLMs for each role in the workflow.\n"
                "Include both local (Ollama) and cloud options where relevant.\n"
                "Return valid JSON only — no explanation, no markdown."
            ),
        }
    ],
    format=FinalResponse.model_json_schema(),
)

raw_json = struct_response.message.content
print("── Raw JSON ────────────────────────────")
print(raw_json)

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
