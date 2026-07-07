from langgraph.graph import StateGraph
from .nodes.research_node import research_node
from .nodes.analysis_node import analysis_node
from .nodes.writing_node import writing_node
from Shared.unified_metrics import UnifiedMetrics
import os

# Define state structure
graph = StateGraph(dict)

# Add nodes
graph.add_node("research", research_node)
graph.add_node("analysis", analysis_node)
graph.add_node("writing", writing_node)

# Define edges (workflow)
graph.set_entry_point("research")
graph.add_edge("research", "analysis")
graph.add_edge("analysis", "writing")

# Compile
app = graph.compile()

# ------------------------
# RUN EXPERIMENT
# ------------------------
if __name__ == "__main__":
    topics = UnifiedMetrics.get_topics_from_file()

    if not topics:
        print("No topics found. Please ensure 'Topics.txt' is present and contains topics.")
        exit(1)

    for i, query in enumerate(topics, start=1):
        print("-" * 80)
        print(f"TOPIC {i}: {query}")
        print("-" * 80)

        metrics = UnifiedMetrics("LangGraph", query)

        result = app.invoke({
            "input": query,
            "metrics": metrics
            })

        final_output = result["output"]
        metrics = result["metrics"]
        metrics.save_steps()
        metrics.save_summary()
        metrics.report()