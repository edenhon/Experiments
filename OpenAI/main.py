from dotenv import load_dotenv
from openai import OpenAI
from Shared.unified_metrics import UnifiedMetrics
import os
import time
import pandas as pd

load_dotenv(override=True)

openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
else:
    print("OpenAI API Key not set")

client = OpenAI(api_key=openai_api_key)

def _extract_usage_payload(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "total_tokens": getattr(usage, "total_tokens", 0),
    }


def run_openai_workflow(query, llm="gpt-4o-mini"):
    
    metrics = UnifiedMetrics("OpenAI", query)
    
    # Step 1: Information Retrieval
    
    retrieval_prompt = f"""
    Extract key facts about: {query}
    """

    start = time.time()
    retrieval = client.chat.completions.create(
        model=llm,
        messages=[{"role": "user", "content": retrieval_prompt}]
    )
    latency = time.time() - start

    facts = retrieval.choices[0].message.content
    print(f"Facts retrieved: {facts}")
    metrics.add_step("research", latency, usage=_extract_usage_payload(retrieval))

    # Step 2: Analysis
    analysis_prompt = f"""
    Analyze advantages and disadvantages based on:
    {facts}
    """

    start = time.time()
    analysis = client.chat.completions.create(
        model=llm,
        messages=[{"role": "user", "content": analysis_prompt}]
    )
    latency = time.time() - start

    insights = analysis.choices[0].message.content
    print(f"Insights generated: {insights}")
    metrics.add_step("analysis", latency, usage=_extract_usage_payload(analysis))
    
    # Step 3: Final Output
    final_prompt = f"""
    Generate a structured comparison using:
    {insights}
    """
    start = time.time()
    final = client.chat.completions.create(
        model=llm,
        messages=[{"role": "user", "content": final_prompt}]
    )
    latency = time.time() - start
    
    print(f"Final output generated: {final.choices[0].message.content}")
    final_output = final.choices[0].message.content
    metrics.add_step("writing", latency, usage=_extract_usage_payload(final))

    return final.choices[0].message.content, metrics 

if __name__ == "__main__":

    topics = UnifiedMetrics.get_topics_from_file()

    if not topics:
        print("No topics found. Please ensure 'Topics.txt' is present and contains topics.")
        exit(1)

    for i, query in enumerate(topics, start=1):
        print("-" * 80)
        print(f"TOPIC {i}: {query}")
        print("-" * 80)

        llm = os.getenv('LLM_MODEL')

        result, metrics = run_openai_workflow(query, llm)

        metrics.save_steps()
        metrics.save_summary()
        metrics.report()