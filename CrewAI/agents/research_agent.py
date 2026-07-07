from crewai import Agent

def create_research_agent(llm):
     return Agent(
        role="Research Analyst",
        goal="Retrieve relevant information",
        backstory="Expert in gathering reliable facts",
        llm=llm,
        verbose=True
    )
