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
# Writing Node
# ------------------------
def writing_node(state):
    analysis = state["analysis"]
    metrics = state["metrics"]
    print(analysis)
    start = time.time()

    response = client.chat.completions.create(
        model=os.getenv('LLM_MODEL'),
        messages=[{"role": "user", "content": f"Generate a final structured answer based on the analysis:\n{analysis}"}]
    )
    latency = time.time() - start
    
    output = response.choices[0].message.content
    print(f"Writing Node Output: {output}")
    metrics.add_step("writing", output, latency)
    
    return {
        "output": output,
        "metrics": metrics
    }
