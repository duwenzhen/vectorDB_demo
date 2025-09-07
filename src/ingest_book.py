#!/usr/bin/env python3

import sys
import os
from typing import List, Dict, Any
from text_processor import TextProcessor
from enhanced_vector_store import EnhancedVectorStore


def ingest_book(
    file_path: str, 
    collection_name: str = "books_collection",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    chunking_method: str = "paragraphs",
    embedding_model: str = "gemma"
) -> Dict[str, Any]:
    """
    Ingest a book file into the vector database.
    
    Args:
        file_path: Path to the book text file
        collection_name: Name of the vector database collection
        chunk_size: Target size for each chunk
        chunk_overlap: Overlap between chunks
        chunking_method: "paragraphs" or "sentences"
        embedding_model: Must be "gemma"
        
    Returns:
        Dictionary with ingestion results
    """
    print(f"📚 Starting book ingestion: {file_path}")
    print("=" * 60)
    
    # Initialize text processor
    processor = TextProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    # Process the book file
    print("📖 Processing book text...")
    try:
        chunks, metadata = processor.process_book_file(file_path, chunking_method)
    except Exception as e:
        print(f"❌ Error processing book: {e}")
        return {"success": False, "error": str(e)}
    
    print(f"✅ Book processed successfully!")
    print(f"   Title: {metadata.get('title', 'Unknown')}")
    print(f"   Author: {metadata.get('author', 'Unknown')}")
    print(f"   Total chunks: {metadata['total_chunks']}")
    print(f"   Average chunk size: {metadata['cleaned_length'] // metadata['total_chunks']} characters")
    
    # Initialize vector store with EmbeddingGemma
    print(f"\n🗄️  Initializing vector store (collection: {collection_name})...")
    print(f"   Using embedding model: {embedding_model}")
    
    # Load environment variables for HF token
    from dotenv import load_dotenv
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    if not hf_token:
        print("❌ HUGGINGFACE_TOKEN not found in environment")
        print("   Please set it in your .env file")
        return {"success": False, "error": "Missing HuggingFace token"}
    
    vector_store = EnhancedVectorStore(
        collection_name=collection_name,
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    # Prepare metadata for each chunk
    print("\n📝 Preparing chunks for insertion...")
    chunk_metadatas = []
    for i, chunk in enumerate(chunks):
        chunk_metadata = {
            "source": "book",
            "title": metadata.get('title', 'Unknown'),
            "author": metadata.get('author', 'Unknown'),
            "language": metadata.get('language', 'Unknown'),
            "chunk_index": i,
            "total_chunks": len(chunks),
            "chunk_size": len(chunk),
            "chunking_method": chunking_method,
            "source_file": metadata['source_file']
        }
        chunk_metadatas.append(chunk_metadata)
    
    # Insert chunks in batches
    batch_size = 50  # Process in batches to show progress
    total_inserted = 0
    
    print(f"\n⬆️  Inserting {len(chunks)} chunks into vector database...")
    print("   Progress: ", end="", flush=True)
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        batch_metadata = chunk_metadatas[i:i + batch_size]
        
        try:
            # Insert batch
            doc_ids = vector_store.add_texts(batch_chunks, batch_metadata)
            total_inserted += len(doc_ids)
            
            # Show progress
            progress = (i + len(batch_chunks)) / len(chunks) * 100
            print(f"\r   Progress: {progress:.1f}% ({total_inserted}/{len(chunks)})", end="", flush=True)
            
        except Exception as e:
            print(f"\n❌ Error inserting batch {i//batch_size + 1}: {e}")
            return {
                "success": False, 
                "error": str(e),
                "chunks_processed": total_inserted
            }
    
    print("\n✅ Book ingestion completed successfully!")
    
    # Get final collection info
    collection_info = vector_store.get_collection_info()
    
    results = {
        "success": True,
        "book_metadata": metadata,
        "chunks_inserted": total_inserted,
        "collection_info": collection_info,
        "ingestion_settings": {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunking_method": chunking_method
        }
    }
    
    print("\n📊 Ingestion Summary:")
    print(f"   Collection: {collection_info['name']}")
    print(f"   Total documents in collection: {collection_info['count']}")
    print(f"   Book chunks inserted: {total_inserted}")
    print(f"   Embedding model: {collection_info['model_name']}")
    
    return results


def search_book_demo(collection_name: str = "books_collection", query: str = None, embedding_model: str = "gemma"):
    """
    Demonstrate searching within the ingested book.
    
    Args:
        collection_name: Name of the collection to search
        query: Optional search query
        embedding_model: Must be "gemma"
    """
    print(f"\n🔍 Book Search Demo")
    print("=" * 40)
    
    # Load environment variables for HF token
    from dotenv import load_dotenv
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    if not hf_token:
        print("❌ HUGGINGFACE_TOKEN not found in environment")
        print("   Cannot search with EmbeddingGemma model")
        return
    
    # Initialize vector store
    vector_store = EnhancedVectorStore(
        collection_name=collection_name,
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    collection_info = vector_store.get_collection_info()
    print(f"📚 Searching in collection: {collection_info['name']}")
    print(f"   Total documents: {collection_info['count']}")
    
    # Use provided query or default
    if query is None:
        query = "travel experiences in France"
    
    print(f"\n🔎 Searching for: '{query}'")
    
    # Search with filter for book content only
    results = vector_store.search(
        query=query,
        n_results=5,
        where={"source": "book"}
    )
    
    print(f"\n📋 Top {len(results['documents'])} Results:")
    print("-" * 60)
    
    for i, (doc, distance, metadata, doc_id) in enumerate(zip(
        results["documents"], 
        results["distances"], 
        results["metadatas"],
        results["ids"]
    )):
        similarity_score = 1 - distance
        print(f"\n{i+1}. Similarity: {similarity_score:.3f}")
        print(f"   Book: {metadata.get('title', 'Unknown')}")
        print(f"   Author: {metadata.get('author', 'Unknown')}")
        print(f"   Chunk: {metadata.get('chunk_index', '?')}/{metadata.get('total_chunks', '?')}")
        # Display full text content with proper formatting
        clean_doc = doc.strip()
        if clean_doc.startswith('* * *'):
            clean_doc = clean_doc.replace('* * *', '').strip()
        
        print(f"   Full text:")
        print(f"   {'-' * 60}")
        # Indent each line for better readability
        for line in clean_doc.split('\n'):
            print(f"   {line}")
        print(f"   {'-' * 60}")
        print(f"   ID: {doc_id}")


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python ingest_book.py <book_file> [collection_name] [embedding_model]")
        print("  python ingest_book.py search [collection_name] [query] [embedding_model]")
        print()
        print("Examples:")
        print("  python ingest_book.py ./data/book.txt")
        print("  python ingest_book.py ./data/book.txt travel_books")
        print("  python ingest_book.py ./data/book.txt travel_books gemma")
        print("  python ingest_book.py search")
        print("  python ingest_book.py search travel_books 'French countryside'")
        print("  python ingest_book.py search travel_books 'Napoleon'")
        sys.exit(1)
    
    if sys.argv[1] == "search":
        collection_name = sys.argv[2] if len(sys.argv) > 2 else "books_collection"
        query = sys.argv[3] if len(sys.argv) > 3 else None
        embedding_model = sys.argv[4] if len(sys.argv) > 4 else "gemma"
        search_book_demo(collection_name, query, embedding_model)
    else:
        file_path = sys.argv[1]
        collection_name = sys.argv[2] if len(sys.argv) > 2 else "books_collection"
        embedding_model = sys.argv[3] if len(sys.argv) > 3 else "gemma"
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            sys.exit(1)
        
        # Ingest the book
        results = ingest_book(file_path, collection_name, embedding_model=embedding_model)
        
        if results["success"]:
            print(f"\n🎉 Success! You can now search the book content with:")
            print(f"   python ingest_book.py search {collection_name}")
        else:
            print(f"\n❌ Ingestion failed: {results.get('error', 'Unknown error')}")
            sys.exit(1)


if __name__ == "__main__":
    main()