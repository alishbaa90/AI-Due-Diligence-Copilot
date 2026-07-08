"""
Shared retrieval logic — every agent uses this function to extract its 
relevant chunks from Supabase. Maintained in a single place so that if 
the embedding model or retrieval logic ever needs to change, only one 
file has to be updated.
"""

import os
from dotenv import load_dotenv
load_dotenv()

from google import genai
from supabase import create_client

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

EMBEDDING_MODEL = "gemini-embedding-001"


def embed_query(text: str) -> list[float]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[text],
        config={"output_dimensionality": 768},
    )
    return result.embeddings[0].values


def retrieve_chunks(query: str, top_k: int = 8) -> list[dict]:
    """
    Embeds the query and retrieves the most relevant text chunks from Supabase. 
    Each agent sends a distinct query tailored to its specific domain (for 
    example, the Risk Agent will send queries like "risks, litigation, uncertainties").
    """
    query_vector = embed_query(query)
    response = supabase.rpc("match_document_chunks", {
        "query_embedding": query_vector,
        "match_count": top_k,
    }).execute()
    return response.data


def format_chunks_for_prompt(chunks: list[dict], prefix: str) -> str:
    """
    Formats the retrieved chunks and assigns a UNIQUE tag to each chunk 
    (such as "Risk-1", "Growth-1") — ensuring that when the Summary Agent 
    combines outputs from different agents, the source numbers never collide 
    or cause confusion.
    """
    formatted = []
    for i, chunk in enumerate(chunks, 1):
        tag = f"{prefix}-{i}"
        formatted.append(f"[{tag}: {chunk['section']}]\n{chunk['content']}\n")
    return "\n".join(formatted)

def retrieve_financial_line_items(query: str, top_k: int = 6) -> list[dict]:
    """
    Searches from the financial_line_items table — these are structured, 
    verified numbers (extracted from Phase 2's table extraction process), 
    making them much more reliable than raw paragraph text for exact figures.
    """
    query_vector = embed_query(query)
    response = supabase.rpc("match_financial_line_items", {
        "query_embedding": query_vector,
        "match_count": top_k,
    }).execute()
    return response.data


def format_line_items_for_prompt(items: list[dict]) -> str:
    """
    Formats the structured rows into a clean table-like text.
    """
    lines = []
    for item in items:
        lines.append(
            f"- {item['line_item']} | {item['statement']} | "
            f"2025: {item.get('year_2025', 'N/A')} | 2024: {item.get('year_2024', 'N/A')}"
        )
    return "\n".join(lines)

def retrieve_key_financial_metrics(top_k_per_metric: int = 2) -> list[dict]:
    """
    Instead of relying on a generic query, it performs separate, targeted searches for each important financial
    metric — ensuring no key figures (revenue, profit, operating profit, EBITDA) are missed.
    """
    metrics = [
        "total revenue",
        "net profit",
        "operating profit",
        "EBITDA",
        "earnings per share",
    ]

    all_items = []
    seen_ids = set()

    for metric in metrics:
        results = retrieve_financial_line_items(query=metric, top_k=top_k_per_metric)
        for item in results:
            if item["id"] not in seen_ids:
                all_items.append(item)
                seen_ids.add(item["id"])

    return all_items