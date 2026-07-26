from autogen import AssistantAgent, UserProxyAgent
from dotenv import load_dotenv
from Shared.unified_metrics import UnifiedMetrics
import os
import time
import tiktoken

load_dotenv(override=True)

config_list = [
    {
        "model": os.getenv('LLM_MODEL'),
        "api_key": os.getenv("OPENAI_API_KEY")
    }
]

start = time.time()

# Define agents
researcher = AssistantAgent(
    name="Researcher",
    system_message="Retrieve key facts about topics.",
    llm_config={"config_list": config_list}
)

analyst = AssistantAgent(
    name="Analyst",
    system_message="Analyze advantages and disadvantages.",
    llm_config={"config_list": config_list}
)

writer = AssistantAgent(
    name="Writer",
    system_message="Generate a structured final response.",
    llm_config={"config_list": config_list}
)

user = UserProxyAgent(
    name="User",
    human_input_mode="NEVER",
    code_execution_config=False,
    max_consecutive_auto_reply=1
)

def safe_message(text):
    if not text or text.strip() == "":
        raise ValueError("Message is empty!")
    return text.strip()

def get_last_message(chat_result):
    return chat_result.chat_history[-1]["content"]


def _normalize_usage(usage):
    if not usage:
        return None

    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", usage.get("prompt_input_tokens", 0))
        completion_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
        total_tokens = usage.get("total_tokens", (prompt_tokens or 0) + (completion_tokens or 0))
        return {
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "total_tokens": int(total_tokens or 0),
        }

    return None


def _extract_usage_from_agent(agent):
    if agent is None:
        return None

    for method_name in ("get_actual_usage", "get_total_usage"):
        method = getattr(agent, method_name, None)
        if callable(method):
            usage = method()
            normalized = _normalize_usage(usage)
            if normalized and any(normalized.values()):
                return normalized

    return None


# Define workflow via conversation
def run_autogen_workflow(query):

    metrics = UnifiedMetrics("AutoGen", query)
    
    query = query.strip()

    message = f"Retrieve key facts about: {query}"
    print(f"User: {message}")

    # Step 1: Research
    start = time.time()
    research_chat = user.initiate_chat(
        researcher,
        message=safe_message(f"Retrieve key facts about: {query}"),
        max_turns=1
    )
    latency = time.time() - start

    research_output = get_last_message(research_chat)
    print(f"Research output: {research_output}")
    usage = _extract_usage_from_agent(researcher)
    metrics.add_step("research", latency, usage=usage)

    # Step 2: Analysis    
    analysis_prompt = (
        "Based on the following research findings:\n\n"
        f"{research_output}\n\n"
        "Analyze the advantages and disadvantages."
    )

    start = time.time()
    analysis_chat = user.initiate_chat(
        analyst,
        message=safe_message(analysis_prompt),
        max_turns=1
    )
    latency = time.time() - start
    
    analysis_output = get_last_message(analysis_chat)
    print(f"Analysis output: {analysis_output}")
    usage = _extract_usage_from_agent(analyst)
    metrics.add_step("analysis", latency, usage=usage)

    # Step 3: Final Output
    writing_prompt = (
        "Based on the following analysis:\n\n"
        f"{analysis_output}\n\n"
        "Generate a structured final answer."
    )

    start = time.time()    
    writing_chat = user.initiate_chat(
        writer,
        message=safe_message(writing_prompt),
        max_turns=1
    )    
    latency = time.time() - start

    final_output = get_last_message(writing_chat)
    print(f"Final output: {final_output}")

    usage = _extract_usage_from_agent(writer)
    metrics.add_step("writing", latency, usage=usage)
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
        result, metrics = run_autogen_workflow(query)
        print(result)
        metrics.save_steps()
        metrics.save_summary()
        index += 1

