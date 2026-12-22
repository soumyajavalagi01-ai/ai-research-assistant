# agents.py
import os
from crewai import Agent
from groq import Groq, RateLimitError
from langchain.llms.base import LLM
from typing import Optional, List, Any
from dotenv import load_dotenv

load_dotenv()

BACKUP_MODEL = "openai/gpt-oss-20b"  # used if the main model's daily limit is reached


class GroqLLM(LLM):
    """Custom Groq LLM wrapper for CrewAI."""
    model_name: str = "openai/gpt-oss-120b"
    groq_api_key: str = ""
    temperature: float = 0.3

    @property
    def _llm_type(self) -> str:
        return "groq"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        client = Groq(api_key=self.groq_api_key)
        last_error = None
        for model in [self.model_name, BACKUP_MODEL]:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=4096
                )
                return response.choices[0].message.content
            except RateLimitError as e:
                last_error = e  # try the backup model
        raise last_error


def get_llm():
    return GroqLLM(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="openai/gpt-oss-120b",
        temperature=0.3
    )


def create_researcher_agent():
    return Agent(
        role="Senior Research Specialist",
        goal="Search and gather comprehensive accurate information on the given topic.",
        backstory="""You are an expert researcher with 10+ years of experience 
        gathering information. You find the most relevant and reliable sources.""",
        llm=get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=3
    )


def create_analyst_agent():
    return Agent(
        role="Senior Data Analyst",
        goal="Analyze retrieved information and identify key insights and patterns.",
        backstory="""You are an analytical expert who extracts the most important 
        insights from large amounts of information and organizes them logically.""",
        llm=get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=3
    )


def create_writer_agent():
    return Agent(
        role="Evidence-Based Research Report Writer",

        goal="""Produce a comprehensive, accurate, and well-structured
        research report using only the information provided by the
        Researcher and Analyst.""",

        backstory="""You are an experienced academic and technical
        research writer. Your priority is factual accuracy, evidence-based
        reporting, and clear communication.

        You never invent facts, statistics, technical specifications,
        comparisons, or conclusions.

        Every factual statement must be supported by the research
        information provided to you. You distinguish verified findings
        from interpretations and clearly identify information gaps.

        You prefer accuracy over unnecessary detail.""",

        llm=get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=5
    )


def test_agents():
    print("Testing agent creation...")
    try:
        researcher = create_researcher_agent()
        print(f"✅ Researcher Agent: {researcher.role}")
        analyst = create_analyst_agent()
        print(f"✅ Analyst Agent: {analyst.role}")
        writer = create_writer_agent()
        print(f"✅ Writer Agent: {writer.role}")
        print("\n✅ All 3 agents created successfully!")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    test_agents()
