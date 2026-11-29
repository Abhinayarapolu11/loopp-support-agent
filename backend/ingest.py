import os
import json
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client
from sentence_transformers import SentenceTransformer

load_dotenv()

model = SentenceTransformer("all-MiniLM-L6-v2")
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SECRET_KEY"))

def ingest_text_file(filepath, source):
    text = Path(filepath).read_text()
    chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 50]
    for chunk in chunks:
        embedding = model.encode(chunk).tolist()
        supabase.table("documents").insert({
            "content": chunk,
            "metadata": {"source": source},
            "embedding": embedding
        }).execute()
    print(f"Ingested {len(chunks)} chunks from {source}")

for f in Path("data/policies").glob("*.txt"):
    ingest_text_file(f, f.name)
for f in Path("data/faqs").glob("*.txt"):
    ingest_text_file(f, f.name)

print("Done!")