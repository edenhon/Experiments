from crewai import Task
from dotenv import load_dotenv
from .agents.research_agent import create_research_agent
from .agents.analysis_agent import create_analysis_agent
from .agents.writer_agent import create_writer_agent
from Shared.unified_metrics import UnifiedMetrics
import time
import os

load_dotenv(override=True)

llm_model = os.getenv('LLM_MODEL')

research_agent = create_research_agent(llm=llm_model)
analysis_agent = create_analysis_agent(llm=llm_model)
writer_agent = create_writer_agent(llm=llm_model)

def _get_usage_value(summary, key, default=0):
    if summary is None:
        return default
    if isinstance(summary, dict):
        return summary.get(key, default)
    return getattr(summary, key, default)


def _extract_usage_from_llm(llm):
    if llm is None:
        return None

    summary = None
    if hasattr(llm, "get_token_usage_summary"):
        summary = llm.get_token_usage_summary()

    if summary is None:
        raw_usage = getattr(llm, "_token_usage", None)
        if isinstance(raw_usage, dict):
            summary = raw_usage

    if summary is None:
        return None

    return {
        "prompt_tokens": _get_usage_value(summary, "prompt_tokens", 0),
        "completion_tokens": _get_usage_value(summary, "completion_tokens", 0),
        "total_tokens": _get_usage_value(summary, "total_tokens", 0),
    }


def _record_step(metrics, step_name, latency, llm):
    usage = _extract_usage_from_llm(llm)
    metrics.add_step(step_name, latency, usage=usage)
    return usage


def run_crewai(query):
    metrics = UnifiedMetrics("CrewAI", query)

    # ------------------------
    # STEP 1: Research
    # ------------------------
    
    research_task = Task(
        description=f"Retrieve key facts about: {query}",
        agent=research_agent,
        expected_output="List of facts"
    )

    start = time.time()
    research_output = research_agent.execute_task(research_task)
    latency = time.time() - start

    print(f"Research output: {research_output}")
    _record_step(metrics, "research", latency, research_agent.llm)

    # ------------------------
    # STEP 2: Analysis
    # ------------------------
    analysis_task = Task(
        description=f"""
        Based on the following research findings:

        {research_output}

        Analyze the advantages and disadvantages.
        """,
        agent=analysis_agent,
        expected_output="Detailed comparison of pros and cons",
        context=[research_task]
    )

    start = time.time()
    analysis_output = analysis_agent.execute_task(analysis_task)
    latency = time.time() - start

    print(f"Analysis output: {analysis_output}")
    _record_step(metrics, "analysis", latency, analysis_agent.llm)

    # ------------------------
    # STEP 3: Writing
    # ------------------------
    writing_task = Task(
        description=f"""
        Based on the following analysis:

        {analysis_output}

        Generate a clear and structured final answer.
        """,
        agent=writer_agent,
        expected_output="Final structure response",
        context=[analysis_task]
    )

    start = time.time()
    final_output = writer_agent.execute_task(writing_task)
    latency = time.time() - start

    print(f"Final output: {final_output}")
    _record_step(metrics, "writing", latency, writer_agent.llm)

    return final_output, metrics

if __name__ == "__main__":
    topics = UnifiedMetrics.get_topics_from_file()

    if not topics:
        print("No topics found. Please ensure 'Topics.txt' is present and contains topics.")
        exit(1)

    index = 0
    while index < len(topics):
        topic_number = index + 1
        print("-" * 80)
        print(f"TOPIC {topic_number}:")
        print(f"{topics[index]}")
        print("-" * 80)
        print()

        query = topics[index]
        print(f"Running CrewAI with query: {query}")
        result, metrics = run_crewai(query)
        metrics.save_steps()
        metrics.save_summary()
        metrics.report()
        index += 1