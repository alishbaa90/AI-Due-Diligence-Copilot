"""
Semantic Search Test
============================================
Verifies that the embeddings are functioning correctly — embeds the user's 
query and retrieves the most relevant semantic text chunks from Supabase.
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


def search(question: str, top_k: int = 5):
    query_vector = embed_query(question)

    response = supabase.rpc("match_document_chunks", {
        "query_embedding": query_vector,
        "match_count": top_k,
    }).execute()

    print(f"\nQuery: {question}\n" + "=" * 60)
    for row in response.data:
        print(f"[{row['similarity']:.3f}] {row['section']}")
        print(f"   {row['content'][:200]}...")
        print()


if __name__ == "__main__":
    search("What was the company's profit and revenue growth?")
    search("What are the main risks facing the company?")
    search("Tell me about acquisitions the company made")