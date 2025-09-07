#!/usr/bin/env python3

import sys
from enhanced_vector_store import EnhancedVectorStore
from dotenv import load_dotenv
import os

def search_with_full_text(query: str, n_results: int = 3, collection_name: str = "books_collection"):
    """Search and display full text results."""
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    if not hf_token:
        print("❌ HUGGINGFACE_TOKEN not found in environment")
        return
    
    # Initialize vector store
    vector_store = EnhancedVectorStore(
        collection_name=collection_name,
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    info = vector_store.get_collection_info()
    print(f"🔍 Full Text Search")
    print("=" * 70)
    print(f"Collection: {info['name']}")
    print(f"Documents: {info['count']}")
    print(f"Query: '{query}'")
    print(f"Results: {n_results}")
    print()
    
    # Perform search
    results = vector_store.search(query, n_results=n_results)
    
    for i, (doc, distance, metadata, doc_id) in enumerate(zip(
        results["documents"], 
        results["distances"], 
        results["metadatas"],
        results["ids"]
    )):
        similarity_score = 1 - distance
        chunk_idx = metadata.get("chunk_index", "?")
        total_chunks = metadata.get("total_chunks", "?")
        
        print(f"📄 Result {i+1}/{n_results}")
        print(f"   Similarity: {similarity_score:.3f}")
        print(f"   Chunk: {chunk_idx}/{total_chunks}")
        print(f"   Length: {len(doc)} characters")
        print()
        print("   📖 FULL TEXT:")
        print("   " + "=" * 65)
        
        # Clean and display full text
        clean_doc = doc.strip()
        if clean_doc.startswith('* * *'):
            clean_doc = clean_doc.replace('* * *', '').strip()
        
        for line in clean_doc.split('\n'):
            print(f"   {line}")
        
        print("   " + "=" * 65)
        print()

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python search_full.py <query> [num_results]")
        print()
        print("Examples:")
        print("  python search_full.py 'Napoleon Bonaparte'")
        print("  python search_full.py 'French countryside' 2")
        sys.exit(1)
    
    query = sys.argv[1]
    n_results = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    
    search_with_full_text(query, n_results)

if __name__ == "__main__":
    main()