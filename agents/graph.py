"""
Multi-Agent LangGraph Pipeline
==========================================
3 agents: Risk Agent -> Growth Agent -> Summary Agent
Every agent does their work independently, then the Summary Agent combines their outputs to create a final report.
"""

import os
from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict
from google import genai
from langgraph.graph import StateGraph, END

from retrieval import (
    retrieve_chunks,
    retrieve_financial_line_items,
    retrieve_key_financial_metrics,
    format_chunks_for_prompt,
    format_line_items_for_prompt,
)

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
GENERATION_MODEL = "gemini-2.5-flash"  



class DueDiligenceState(TypedDict):
    company: str
    risk_analysis: str
    growth_analysis: str
    final_summary: str


# ---------------------------------------------------------------------------
# AGENT 1: RISK AGENT
# ---------------------------------------------------------------------------

def risk_agent(state: DueDiligenceState) -> DueDiligenceState:
    print("[Risk Agent] Retrieving risk-related chunks...")
    chunks = retrieve_chunks(
        query=f"risks, uncertainties, litigation, competitive threats, regulatory risk facing {state['company']}",
        top_k=8,
    )
    context = format_chunks_for_prompt(chunks, prefix="Risk")

    prompt = f"""You are a risk analyst reviewing {state['company']}'s annual report.

Based ONLY on the following source excerpts, write a concise risk assessment
(4-6 bullet points). Each point must cite which source it came from using
the exact tag format shown, like this: "Revenue concentration risk [Risk-2]."

If the excerpts don't contain enough information for a claim, say so rather
than inventing details.

SOURCE EXCERPTS:
{context}
"""

    response = client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
    state["risk_analysis"] = response.text
    print("[Risk Agent] Done.")
    return state


# ---------------------------------------------------------------------------
# AGENT 2: GROWTH AGENT
# ---------------------------------------------------------------------------

def growth_agent(state: DueDiligenceState) -> DueDiligenceState:
    print("[Growth Agent] Retrieving growth-related chunks...")
    narrative_query = f"revenue growth, new markets, acquisitions, expansion, profitability improvements for {state['company']}"
    chunks = retrieve_chunks(query=narrative_query, top_k=8)
    context = format_chunks_for_prompt(chunks, prefix="Growth")

    print("[Growth Agent] Retrieving structured financial figures...")
    financial_query = f"revenue, net profit, operating profit, EBITDA figures for {state['company']}"
    line_items = retrieve_key_financial_metrics(top_k_per_metric=2)
    structured_data = format_line_items_for_prompt(line_items)

    prompt = f"""You are a growth analyst reviewing {state['company']}'s annual report.

Write a concise growth and opportunity assessment (4-6 bullet points).
Use the STRUCTURED FINANCIAL DATA below as the authoritative source for
any specific numbers (revenue, profit, etc.) — these come from verified
financial statement tables and are more reliable than narrative text.
Use the NARRATIVE EXCERPTS for context, strategy, and qualitative points.

Cite narrative claims like "[Growth-2]" and structured data claims like
"[Financial Data]".

If a number appears in both sources but differs, trust the STRUCTURED
FINANCIAL DATA and note the discrepancy briefly.

STRUCTURED FINANCIAL DATA:
{structured_data}

NARRATIVE EXCERPTS:
{context}
"""

    response = client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
    state["growth_analysis"] = response.text
    print("[Growth Agent] Done.")
    return state

# ---------------------------------------------------------------------------
# AGENT 3: SUMMARY AGENT
# ---------------------------------------------------------------------------

def summary_agent(state: DueDiligenceState) -> DueDiligenceState:
    print("[Summary Agent] Synthesizing final report...")

    prompt = f"""You are a senior investment analyst. Combine the following
risk and growth analyses for {state['company']} into a single executive
summary (max 200 words) for an investment committee. Preserve the source
citations exactly as given. Note: citation tags like [Risk-2] or [Growth-4] are unique identifiers —
preserve them exactly as written, do not renumber them.

RISK ANALYSIS:
{state['risk_analysis']}

GROWTH ANALYSIS:
{state['growth_analysis']}
"""

    response = client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
    state["final_summary"] = response.text
    print("[Summary Agent] Done.")
    return state


# ---------------------------------------------------------------------------
# BUILD THE GRAPH
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(DueDiligenceState)

    graph.add_node("risk_agent", risk_agent)
    graph.add_node("growth_agent", growth_agent)
    graph.add_node("summary_agent", summary_agent)

    graph.set_entry_point("risk_agent")
    graph.add_edge("risk_agent", "growth_agent")
    graph.add_edge("growth_agent", "summary_agent")
    graph.add_edge("summary_agent", END)

    return graph.compile()