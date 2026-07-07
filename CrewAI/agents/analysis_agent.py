from crewai import Agent

def create_analysis_agent(llm):
    return Agent(
        role="Data Analyst",
        goal="Analyze information critically",
        backstory="Expert in evaluating pros and cons",
        llm=llm,
        verbose=True
    )