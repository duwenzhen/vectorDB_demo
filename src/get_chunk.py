#!/usr/bin/env python3

from enhanced_vector_store import EnhancedVectorStore
from dotenv import load_dotenv
import os

def get_chunk_by_index(chunk_index: int):
    """Get a specific chunk by its index."""
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    vector_store = EnhancedVectorStore(
        collection_name="books_collection",
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    # Get chunks with metadata where chunk_index matches
    results = vector_store.collection.get(
        where={"chunk_index": chunk_index},
        include=["documents", "metadatas"]
    )
    
    if results["documents"]:
        doc = results["documents"][0]
        metadata = results["metadatas"][0]
        
        print(f"📄 Chunk {chunk_index}")
        print(f"Length: {len(doc)} characters")
        print(f"Title: {metadata.get('title', 'Unknown')}")
        print()
        print("Full Text:")
        print("=" * 70)
        print(doc)
        print("=" * 70)
    else:
        print(f"❌ Chunk {chunk_index} not found")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python get_chunk.py <chunk_index>")
        sys.exit(1)
    
    chunk_index = int(sys.argv[1])
    get_chunk_by_index(chunk_index)