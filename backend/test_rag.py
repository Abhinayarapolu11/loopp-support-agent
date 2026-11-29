import os
from dotenv import load_dotenv
from supabase import create_client
from sentence_transformers import SentenceTransformer

load_dotenv()

model = SentenceTransformer("all-MiniLM-L6-v2")
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SECRET_KEY"))

def search(query, top_k=3):
    embedding = model.encode(query).tolist()
    result = supabase.rpc("match_documents", {
        "query_embedding": embedding,
        "match_count": top_k
    }).execute()
    
    print(f"\nQuery: {query}")
    print(f"Raw result count: {len(result.data)}")
    print("-" * 60)
    for i, row in enumerate(result.data, 1):
        print(f"\n[{i}] Source: {row['metadata']['source']}")
        print(f"    Similarity: {row['similarity']:.3f}")
        print(f"    Content: {row['content'][:200]}...")

# Test queries
search("can I get a refund?")
search("how do I cancel my subscription?")
search("what happens if my payment fails?")
search("what does the pro plan include?")