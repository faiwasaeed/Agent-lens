from openai import OpenAI
from ollama import chat
import json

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
    
client = OpenAI()

# =========================
# STEP 1: OpenAI (Planner)
# =========================
user_query = "Build an agentic AI coding assistant"

planner_prompt = f"""
You are an AI system planner.

Analyze this request:
{user_query}

Return:
- workflow name
- required roles (planner, coder, tool-user, etc.)
- reasoning complexity
- need for local vs cloud

Be concise.
"""

planner_response = client.responses.create(
    model="gpt-4.1",
    input=planner_prompt
)

plan_text = planner_response.output[0].content[0].text
print("---- OpenAI Plan ----")
print(plan_text)


# =========================
# STEP 2: Ollama (Structured JSON Generator)
# =========================

ollama_prompt = f"""
Based on this plan:

{plan_text}

Recommend best LLMs.

Return structured JSON ONLY.
"""

response = chat(
    model="llama3",
    messages=[{"role": "user", "content": ollama_prompt}],
    format=FinalResponse.model_json_schema()
)

print("---- Ollama Structured Output ----")
print(response.message.content)


# =========================
# STEP 3: Parse JSON into Pydantic
# =========================

parsed = FinalResponse.model_validate_json(response.message.content)

print("---- Parsed Object ----")
print(parsed)