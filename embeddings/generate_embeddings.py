"""
Embedding Generation
================================
Converts each text chunk and financial table row into a vector embedding
using the Gemini API and stores them in the Supabase database via pgvector.
"""
import json
import os
from dotenv import load_dotenv
load_dotenv()
import time
from pathlib import Path
from google import genai
from supabase import create_client


client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

EMBEDDING_MODEL = "gemini-embedding-001"


def get_embedding(text: str, retries: int = 10) -> list[float]:
    """
    gemini-embedding-001 se embedding nikaalta hai. 429 (rate limit) aane
    par yeh tab tak wait karega jab tak Google allow nahi karta.
    """
    for attempt in range(retries):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[text],
                config={"output_dimensionality": 768},
            )
            return result.embeddings[0].values
        except Exception as e:
            if "429" in str(e):
                wait_time = 90  
                print(f"   Rate limited globally. Sleeping for {wait_time}s before retrying...")
                time.sleep(wait_time)
            else:
                print(f"   Attempt {attempt+1} failed with error: {e}")
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to embed text after {retries} attempts due to heavy rate limits.")


def load_progress(progress_file: str) -> set:
    """Loads unique IDs of rows/chunks that have already been processed to prevent duplicates."""
    path = Path(progress_file)
    if path.exists():
        try:
            return set(json.loads(path.read_text()))
        except Exception:
            return set()
    return set()


def save_progress(progress_file: str, done_ids: set):
    """Saves the updated state of processed unique IDs to the progress file."""
    Path(progress_file).write_text(json.dumps(list(done_ids)))


def embed_and_store_chunks(chunks_file: str):
    """
    Reads document_chunks.json and generates an embedding for each chunk. 
    The delay has been increased to ensure free-tier limits are not hit.
    """
    chunks = json.loads(Path(chunks_file).read_text(encoding="utf-8"))
    progress_file = "data/processed/.embedding_progress.json"
    done_ids = load_progress(progress_file)

    print(f"Embedding {len(chunks)} text chunks... ({len(done_ids)} already done)")

    for i, chunk in enumerate(chunks):
        chunk_key = f"{chunk['company']}_{chunk['section']}_{chunk['chunk_index_in_section']}"

        if chunk_key in done_ids:
            continue  # Skip already done

        try:
            embedding = get_embedding(chunk["text"])

            supabase.table("document_chunks").insert({
                "company": chunk["company"],
                "ticker": chunk["ticker"],
                "doc_type": chunk["doc_type"],
                "fiscal_year": chunk["fiscal_year"],
                "section": chunk["section"],
                "chunk_index_in_section": chunk["chunk_index_in_section"],
                "content": chunk["text"],
                "embedding": embedding,
                "source_file": chunk["source_file"],
            }).execute()

            done_ids.add(chunk_key)
            save_progress(progress_file, done_ids)

            time.sleep(3.5)  

            if (i + 1) % 10 == 0:  
                print(f"   -> {i+1}/{len(chunks)} chunks processed successfully")
                
        except Exception as error:
            print(f"Stopping at chunk index {i} due to: {error}")
            print("Progress saved safely. Run the script again to resume.")
            raise error

    print(f"Done. Chunks sync completed.")


def embed_and_store_tables(tables_file: str):
    """
    Reads financial_line_items.json, creates semantic embedding keys for labels, 
    and saves structure data into Supabase. Includes identical resumable safety logic.
    """
    rows = json.loads(Path(tables_file).read_text(encoding="utf-8"))
    progress_file = "data/processed/.tables_progress.json"
    done_ids = load_progress(progress_file)

    print(f"Embedding {len(rows)} table rows... ({len(done_ids)} already done)")

    for i, row in enumerate(rows):
        if not row.get("line_item"):
            continue  

        table_key = f"{row['company']}_{row['statement']}_{row['line_item']}_{i}"

        if table_key in done_ids:
            continue

        try:
            embedding = get_embedding(row["line_item"])

            supabase.table("financial_line_items").insert({
                "company": row["company"],
                "ticker": row["ticker"],
                "fiscal_year": row["fiscal_year"],
                "statement": row["statement"],
                "line_item": row["line_item"],
                "note": row.get("Note"),
                "year_2025": row.get("2025"),
                "year_2024": row.get("2024"),
                "embedding": embedding,
            }).execute()

            done_ids.add(table_key)
            save_progress(progress_file, done_ids)

            time.sleep(3.5)  

            if (i + 1) % 10 == 0:  
                print(f"   -> {i+1}/{len(rows)} rows processed successfully")
                
        except Exception as error:
            print(f"Stopping at table row index {i} due to: {error}")
            print("Table progress saved safely. Run the script again to resume.")
            raise error

    print(f"Done. Table rows sync completed.")


if __name__ == "__main__":
    embed_and_store_chunks("data/processed/sys_annual report_2025_chunks.json")
    embed_and_store_tables("data/processed/sys_2025_tables.json")