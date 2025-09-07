#!/usr/bin/env python3

from enhanced_vector_store import EnhancedVectorStore
from dotenv import load_dotenv
import os

def debug_collection():
    """Debug what's actually stored in the collection."""
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    # Initialize vector store
    vector_store = EnhancedVectorStore(
        collection_name="books_collection",
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    print("🔍 Debugging Collection Contents")
    print("=" * 50)
    
    # Get collection info
    info = vector_store.get_collection_info()
    print(f"Collection: {info['name']}")
    print(f"Documents: {info['count']}")
    print(f"Embedding dimension: {info['embedding_dimension']}")
    
    # Get some sample documents
    print(f"\n📋 Sample Documents:")
    results = vector_store.collection.get(limit=10, include=["documents", "metadatas"])
    
    for i, (doc, metadata) in enumerate(zip(results["documents"], results["metadatas"])):
        chunk_idx = metadata.get("chunk_index", "?")
        print(f"\n{i+1}. Chunk {chunk_idx}:")
        print(f"   Length: {len(doc)} characters")
        print(f"   Content: {repr(doc[:100])}...")  # Use repr to see actual characters
        if len(doc) < 50:
            print(f"   Full content: {repr(doc)}")
    
    # Test a search
    print(f"\n🔎 Test Search Results:")
    search_results = vector_store.search("French", n_results=3)
    
    for i, (doc, distance, metadata) in enumerate(zip(
        search_results["documents"], 
        search_results["distances"], 
        search_results["metadatas"]
    )):
        similarity = 1 - distance
        chunk_idx = metadata.get("chunk_index", "?")
        print(f"\n{i+1}. Chunk {chunk_idx} - Similarity: {similarity:.3f}")
        print(f"   Document length: {len(doc)}")
        print(f"   Document repr: {repr(doc[:100])}...")
        print(f"   Document preview: {doc[:100]}...")

if __name__ == "__main__":
    debug_collection()