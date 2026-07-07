from crewai import Crew, Task
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from .agents.research_agent import create_research_agent
from .agents.analysis_agent import create_analysis_agent
from .agents.writer_agent import create_writer_agent
from Shared.unified_metrics import UnifiedMetrics
import time
import os
import tiktoken
import pandas as pd

load_dotenv(override=True)

llm_model = os.getenv('LLM_MODEL')

research_agent = create_research_agent(llm=llm_model)
analysis_agent = create_analysis_agent(llm=llm_model)
writer_agent = create_writer_agent(llm=llm_model)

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
    metrics.add_step("research", research_output, latency)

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
    metrics.add_step("analysis", analysis_output, latency)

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
    metrics.add_step("writing", final_output, latency)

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