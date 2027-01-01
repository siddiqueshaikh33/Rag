import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()  # loads PINECONE_API_KEY and PINECONE_INDEX_NAME from .env

api_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("PINECONE_INDEX_NAME", "bnss-rag")

if not api_key:
    raise ValueError("Missing PINECONE_API_KEY in .env")

pc = Pinecone(api_key=api_key)

# Create index once (safe to re-run — skips if it already exists)
existing = [idx["name"] for idx in pc.list_indexes()]
if index_name not in existing:
    print(f"Creating index '{index_name}' with integrated llama-text-embed-v2...")
    pc.create_index_for_model(
        name=index_name,
        cloud="aws",
        region="us-east-1",  # Starter free-tier region
        embed={
            "model": "llama-text-embed-v2",
            "field_map": {"text": "chunk_text"},
        },
    )
else:
    print(f"Index '{index_name}' already exists.")

index = pc.Index(index_name)
stats = index.describe_index_stats()
print("Connected! Index stats:", stats)
