# backend/crew.py
import os
from dataclasses import dataclass
from crewai import Agent, Task, Crew, Process, LLM
from backend.tools import WordCountTool, SEOAnalyserTool, ResearchSummaryTool
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str  # "professional", "conversational", "technical"
    target_words: int
    primary_keyword: str


def build_crew(brief: ContentBrief, model: str = "qwen2.5:3b") -> Crew:
    """Assemble a CrewAI crew for a given content brief."""
    llm_model = model if model.startswith("ollama/") else f"ollama/{model}"
    llm = LLM(
        model=llm_model,
        base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        temperature=0.4,
        frequency_penalty=0.6,
        presence_penalty=0.4,
        max_tokens=800,
        extra_body={"options": {"num_ctx": 8192, "repeat_penalty": 1.15}},
    )

    # ── Tools ─────────────────────────────────────────────────────────────────
    word_count_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()
    research_tool = ResearchSummaryTool()

    # ── Agents ────────────────────────────────────────────────────────────────
    researcher = Agent(
        role="Senior Content Researcher",
        goal=f"Produce a concise research brief on '{brief.topic}' for {brief.audience}.",
        backstory="You are a concise researcher who extracts key facts, concepts, and a clear outline without unnecessary fluff.",
        llm=llm,
        tools=[research_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )

    writer = Agent(
        role="Expert Content Writer",
        goal=f"Write a clear {brief.target_words}-word {brief.tone} article about '{brief.topic}' for {brief.audience}.",
        backstory="You are an experienced technical writer who writes clear, well-structured markdown articles directly to the point.",
        llm=llm,
        tools=[],
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )

    editor = Agent(
        role="Senior Content Editor",
        goal="Polish the article for clarity, flow, and conciseness.",
        backstory="You are a sharp editor who tightens prose, fixes flow, and removes repetition while preserving the core article.",
        llm=llm,
        tools=[],
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=f"Optimise the article for the keyword '{brief.primary_keyword}' and append a short SEO summary.",
        backstory="You are an SEO specialist who naturally integrates keywords, adds a meta description, and keeps articles clean and readable.",
        llm=llm,
        tools=[],
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )

    # ── Tasks ─────────────────────────────────────────────────────────────────
    research_task = Task(
        description=f"""Research the topic: "{brief.topic}" for {brief.audience} (keyword: {brief.primary_keyword}).
Use the Research Topic Summariser tool once, then write a brief markdown summary covering:
1. Executive summary (2 sentences)
2. 3 key facts or concepts
3. Short outline with 3 H2 sections""",
        expected_output="A concise markdown research brief under 250 words.",
        agent=researcher,
    )

    writing_task = Task(
        description=f"""Write a {brief.tone} markdown article based on the research brief.
Topic: {brief.topic}
Audience: {brief.audience}
Target word count: {brief.target_words} words
Primary keyword: {brief.primary_keyword}

Include an H1 title, short introduction, 3 H2 sections with practical examples, and a brief conclusion.""",
        expected_output=f"A complete, well-structured markdown article around {brief.target_words} words.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description="""Edit the article for clarity, logical flow, and conciseness.
Remove any repetitive phrasing and ensure clean markdown formatting.""",
        expected_output="The polished article in markdown format.",
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=f"""Optimise the edited article for the primary keyword "{brief.primary_keyword}".
1. Ensure the H1 title and opening paragraph include "{brief.primary_keyword}".
2. Add 2 natural semantic keyword variations in the subheadings or body.
3. Append a 1-sentence Meta Description and a brief 3-line SEO Summary at the very end.""",
        expected_output="The final SEO-optimised markdown article followed by a Meta Description and short SEO Summary.",
        agent=seo_specialist,
        context=[editing_task],
    )

    # ── Crew ──────────────────────────────────────────────────────────────────
    crew = Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )
    return crew