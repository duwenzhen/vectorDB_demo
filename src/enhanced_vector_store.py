# Fix SQLite version issue for ChromaDB
import sys
import sqlite3
if sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__('pysqlite3')
        sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
    except ImportError:
        pass

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional, Union
import uuid
from gemma_embedding_service import GemmaEmbeddingService


class EnhancedVectorStore:
    def __init__(
        self, 
        collection_name: str = "demo_collection", 
        persist_directory: str = "./data/chroma_db",
        embedding_service_type: str = "gemma",
        hf_token: Optional[str] = None,
        cache_folder: Optional[str] = None
    ):
        """
        Initialize enhanced vector store with EmbeddingGemma.
        
        Args:
            collection_name: Name of the collection to use
            persist_directory: Directory to persist the database
            embedding_service_type: Must be "gemma"
            hf_token: HuggingFace token for EmbeddingGemma
            cache_folder: Cache folder for EmbeddingGemma models
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_service_type = embedding_service_type
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Initialize EmbeddingGemma service
        if embedding_service_type != "gemma":
            raise ValueError("Only 'gemma' embedding service is supported")
            
        print("🚀 Initializing EmbeddingGemma service...")
        cache_folder = cache_folder or "/media/wenzhen/SSD1T/huggingface_models"
        self.embedding_service = GemmaEmbeddingService(
            token=hf_token,
            cache_folder=cache_folder
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": f"Enhanced vector database collection using {embedding_service_type}",
                "embedding_service": embedding_service_type
            }
        )
        
        print(f"✅ Enhanced vector store initialized")
        print(f"   Collection: {collection_name}")
        print(f"   Embedding service: {embedding_service_type}")
        print(f"   Embedding dimension: {self.embedding_service.get_embedding_dimension()}")
        print(f"   Current document count: {self.collection.count()}")
    
    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None, doc_id: Optional[str] = None) -> str:
        """
        Add a single text document to the vector store.
        
        Args:
            text: Text content to add
            metadata: Optional metadata dictionary
            doc_id: Optional document ID. If not provided, UUID will be generated
            
        Returns:
            Document ID that was used
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        
        if metadata is None:
            metadata = {}
        
        # Add embedding service info to metadata
        metadata["embedding_service"] = self.embedding_service_type
        
        # Generate embedding
        embedding = self.embedding_service.encode_single(text)
        
        # Add to collection
        self.collection.add(
            documents=[text],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
            ids=[doc_id]
        )
        
        return doc_id
    
    def add_texts(
        self, 
        texts: List[str], 
        metadatas: Optional[List[Dict[str, Any]]] = None, 
        doc_ids: Optional[List[str]] = None,
        show_progress: bool = False
    ) -> List[str]:
        """
        Add multiple text documents to the vector store.
        
        Args:
            texts: List of text contents to add
            metadatas: Optional list of metadata dictionaries
            doc_ids: Optional list of document IDs
            show_progress: Show progress for large batches
            
        Returns:
            List of document IDs that were used
        """
        if doc_ids is None:
            doc_ids = [str(uuid.uuid4()) for _ in texts]
        
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        # Add embedding service info to metadata
        for metadata in metadatas:
            metadata["embedding_service"] = self.embedding_service_type
        
        # Process in batches for better progress tracking
        batch_size = 100
        all_doc_ids = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size]
            batch_doc_ids = doc_ids[i:i + batch_size]
            
            if show_progress:
                progress = (i + len(batch_texts)) / len(texts) * 100
                print(f"   Processing batch: {progress:.1f}% ({i + len(batch_texts)}/{len(texts)})")
            
            # Generate embeddings for batch
            embeddings = self.embedding_service.encode_text(batch_texts)
            
            # Add batch to collection
            self.collection.add(
                documents=batch_texts,
                embeddings=embeddings.tolist(),
                metadatas=batch_metadatas,
                ids=batch_doc_ids
            )
            
            all_doc_ids.extend(batch_doc_ids)
        
        if show_progress:
            print(f"✅ Added {len(all_doc_ids)} documents")
        
        return all_doc_ids
    
    def search(
        self, 
        query: str, 
        n_results: int = 5, 
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Search for similar documents using text query.
        
        Args:
            query: Text query to search for
            n_results: Number of results to return
            where: Optional metadata filter
            
        Returns:
            Dictionary with search results including documents, distances, and metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_service.encode_single(query)
        
        # Perform search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where,
            include=["documents", "distances", "metadatas"]
        )
        
        return {
            "documents": results["documents"][0],
            "distances": results["distances"][0],
            "metadatas": results["metadatas"][0],
            "ids": results["ids"][0]
        }
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the current collection.
        
        Returns:
            Dictionary with collection information
        """
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "embedding_dimension": self.embedding_service.get_embedding_dimension(),
            "embedding_service": self.embedding_service_type,
            "model_name": getattr(self.embedding_service, 'model_name', 'unknown')
        }
    
    def delete_document(self, doc_id: str) -> None:
        """Delete a document by ID."""
        self.collection.delete(ids=[doc_id])
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": f"Enhanced vector database collection using {self.embedding_service_type}",
                "embedding_service": self.embedding_service_type
            }
        )
        print(f"🧹 Cleared collection: {self.collection_name}")
    
    def compare_search_results(self, query: str, n_results: int = 3) -> None:
        """
        Compare search results if multiple embedding services are available.
        """
        print(f"\n🔍 Search Query: '{query}'")
        print("=" * 60)
        
        # Current results
        results = self.search(query, n_results)
        
        print(f"\n📊 Results using {self.embedding_service_type.upper()}:")
        print("-" * 40)
        
        for i, (doc, distance, metadata) in enumerate(zip(
            results["documents"], 
            results["distances"], 
            results["metadatas"]
        )):
            similarity_score = 1 - distance
            print(f"\n{i+1}. Similarity: {similarity_score:.3f}")
            print(f"   Text: {doc[:100]}{'...' if len(doc) > 100 else ''}")
            if 'title' in metadata:
                print(f"   Source: {metadata['title']}")