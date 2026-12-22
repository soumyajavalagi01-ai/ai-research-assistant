# crew.py
import os
from crewai import Task, Crew, Process
from agents import create_researcher_agent, create_analyst_agent, create_writer_agent
from search_tool import search_web
from rag_engine import (
    get_chroma_client,
    get_or_create_collection,
    store_search_results,
    retrieve_relevant_chunks
)
from dotenv import load_dotenv

load_dotenv()

def run_research(topic: str) -> dict:
    """
    Main pipeline:
    1. Search web (Tavily)
    2. Store in ChromaDB (RAG Indexing)
    3. Retrieve relevant chunks (RAG Retrieval)
    4. Run 3 agents (Researcher → Analyst → Writer)
    5. Return final report
    """
    status_updates = []

    # ── STEP 1: WEB SEARCH ──
    status_updates.append("🔍 Searching the web for latest information...")
    search_results = search_web(topic, max_results=6)
    status_updates.append(f"✅ Found {len(search_results)} web sources")

    # ── STEP 2: RAG INDEXING ──
    status_updates.append("📥 Storing search results in ChromaDB (RAG Indexing)...")
    chroma_client = get_chroma_client()
    collection = get_or_create_collection(chroma_client)
    chunks_stored = store_search_results(collection, search_results, topic)
    status_updates.append(f"✅ Stored {chunks_stored} chunks in vector database")

    # ── STEP 3: RAG RETRIEVAL ──
    status_updates.append("🔎 Retrieving most relevant chunks (Semantic Search)...")
    relevant_chunks = retrieve_relevant_chunks(collection, topic, top_k=4)

    # Format chunks for agents
    context = "\n\n".join([
        f"Source: {c['title']}\nURL: {c['url']}\nContent: {c['content']}"
        for c in relevant_chunks
    ])
    status_updates.append(f"✅ Retrieved {len(relevant_chunks)} relevant chunks via RAG")

    # ── STEP 4: CREATE AGENTS ──
    status_updates.append("🤖 Initializing AI Agents...")
    researcher = create_researcher_agent()
    analyst = create_analyst_agent()
    writer = create_writer_agent()

    # ── STEP 5: CREATE TASKS ──
    research_task = Task(
    description=f"""
    Research the following topic: "{topic}"

    You MUST use only the web-sourced information provided below.

    RETRIEVED INFORMATION:
    {context}

    Follow these rules strictly:

    1. Read all retrieved information carefully.
    2. Extract only facts explicitly supported by the retrieved information.
    3. Do not use your own background knowledge to fill missing information.
    4. Do not introduce technical terms, algorithms, statistics,
       examples, dates, or claims that are not present in the sources.
    5. For every important finding, identify the supporting source.
    6. Preserve the original source title and URL exactly as provided.
    7. If a source excerpt is incomplete, do not guess what the missing
       information contains.
    8. If information is insufficient, explicitly state that.
    9. Do not invent sources, URLs, quotations, or references.
    10. Avoid repeating the same finding.

    Use this output structure:

    ## Topic Overview
    Explain the topic using only supported information.

    ## Key Findings
    List 5-7 findings, if sufficient evidence is available.
    Attach the supporting source title and URL to each finding.

    ## Supporting Evidence
    Include relevant information from the retrieved sources.

    ## Evidence Gaps
    Identify missing, incomplete, or unsupported information.

    ## Sources
    List only the sources present in the retrieved information.

    Accuracy and source traceability are more important than report length.
    """,
    agent=researcher,
    expected_output=(
        "An evidence-based research summary containing verified findings, "
        "supporting source titles and URLs, evidence gaps, and sources."
    )
)

    analysis_task = Task(
    description=f"""
    Analyze the research findings about "{topic}".

    ORIGINAL RETRIEVED RESEARCH CONTEXT:
    {context}

    Use the Researcher's summary and original retrieved information.

    Follow these rules strictly:

    1. Analyze only information explicitly supported by the sources.
    2. Do not introduce facts from your own knowledge.
    3. Do not invent technical terms, algorithms, statistics,
       examples, comparisons, or conclusions.
    4. Verify every finding against the original retrieved information.
    5. For every finding, identify its supporting source title and URL.
    6. If a claim has no direct supporting evidence, exclude it.
    7. Do not assume incomplete source excerpts contain missing information.
    8. Identify conflicting information and evidence gaps.
    9. Do not create new sources or modify source URLs.

    Output structure:

    ## Verified Key Insights
    List 5-7 insights if sufficient evidence exists.
    Include supporting source titles and URLs.

    ## Important Findings
    Organize verified findings by theme.

    ## Evidence Gaps
    Explain what cannot be established from the available sources.

    ## Conflicting Information
    Identify any contradictions, if present.

    Accuracy and evidence traceability are more important
    than producing a large number of insights.
    """,
    agent=analyst,
    context=[research_task],
    expected_output=(
        "An evidence-based analysis containing verified insights, "
        "supporting sources, and evidence gaps."
    )
)

    
    writing_task = Task(
    description=f"""
    Write a professional, evidence-based research report on "{topic}".

    ORIGINAL RETRIEVED RESEARCH CONTEXT:
    {context}

    Use the Researcher's summary and Analyst's findings.
    Verify factual claims against the original retrieved context.

    STRICT RULES:

    1. Use only facts supported by the retrieved research.
    2. Do not use your own background knowledge.
    3. Do not invent statistics, dates, examples, technical details,
       comparisons, or conclusions.
    4. Every important factual claim must have a traceable source.
    5. Cite sources using their exact titles.
    6. Never create arbitrary numbered citations such as [1], [2], [3].
    7. Never invent or modify source titles and URLs.
    8. If evidence is insufficient, explicitly mention the limitation.
    9. Do not treat an incomplete source excerpt as complete evidence.
    10. Do not repeat unsupported claims from previous agents.
    11. Do not claim that RAG guarantees factual accuracy or eliminates
        hallucinations unless the retrieved evidence explicitly supports it.

    CITATION FORMAT:

    After each important finding, include:
    [Source: Exact source title | URL: Exact original URL]

    In the Sources section, list only sources present in the
    original retrieved research context.

    REPORT STRUCTURE:

    # Research Report: {topic}

    ## Executive Summary
    Summarize the verified findings.

    ## Key Findings
    Present important findings with their source citations.

    ## Detailed Analysis
    Explain the findings using available evidence.

    ## Trends & Insights
    Include only trends directly supported by the research.
    Mention evidence gaps.

    ## Conclusion
    Summarize the verified findings without introducing new claims.

    ## Sources
    List the exact source titles and URLs used in the report.

    Before submitting, verify that every factual claim is supported
    by the retrieved research.

    Accuracy and source traceability are more important than report length.
    """,
    agent=writer,
    context=[research_task, analysis_task],
    expected_output=(
        "A professional evidence-based research report with verified "
        "findings, traceable source citations, and evidence gaps."
    )
)
    # ── STEP 6: RUN CREW ──
    status_updates.append("⚙️ Running Multi-Agent pipeline (Researcher → Analyst → Writer)...")

    crew = Crew(
        agents=[researcher, analyst, writer],
        tasks=[research_task, analysis_task, writing_task],
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff()
    status_updates.append("✅ Research report generated successfully!")

    return {
    "report": str(result),
    "sources": [r["url"] for r in search_results],

    "retrieved_contexts": [
        c["content"] for c in relevant_chunks
    ],

    "retrieved_chunks": relevant_chunks,

    "chunks_stored": chunks_stored,
    "chunks_retrieved": len(relevant_chunks),
    "status_updates": status_updates
}


def test_crew():
    """Test the full pipeline with a sample topic."""
    print("🚀 Testing full pipeline...")
    print("Topic: Generative AI in 2026")
    print("-" * 50)

    result = run_research("Generative AI in 2026")

    print("\n" + "=" * 50)
    print("✅ PIPELINE COMPLETE!")
    print(f"Sources found: {len(result['sources'])}")
    print(f"Chunks stored: {result['chunks_stored']}")
    print(f"Chunks retrieved: {result['chunks_retrieved']}")
    print("\n📄 REPORT PREVIEW (first 500 chars):")
    print(result["report"][:500])

if __name__ == "__main__":
    test_crew()