from openai import OpenAI
from dotenv import load_dotenv
from Shared.unified_metrics import UnifiedMetrics
import time
import os
import pandas as pd

load_dotenv(override=True)

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)

# ------------------------
# Research Node
# ------------------------
def research_node(state):
    query = state["input"]
    metrics = state["metrics"]

    start = time.time()
    print(query)
    response = client.chat.completions.create(
        model=os.getenv('LLM_MODEL'),
        messages=[{"role": "user", "content": f"Retrieve key facts about {query}"}]
    )
    latency = time.time() - start

    output = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    usage_payload = None
    if usage is not None:
        usage_payload = {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
    print(f"research output: {output}")
    metrics.add_step("research", latency, usage=usage_payload)

    return {
        "research": output,
        "metrics": metrics
    }