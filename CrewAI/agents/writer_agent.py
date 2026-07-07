from crewai import Agent

def create_writer_agent(llm):
    return Agent(
        role="Content Writer",
        goal="Generate final structured answer",
        backstory="Expert in summarization and writing",
        llm=llm,
        verbose=True
    )