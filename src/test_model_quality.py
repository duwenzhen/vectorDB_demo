#!/usr/bin/env python3

from enhanced_vector_store import EnhancedVectorStore
from dotenv import load_dotenv
import os
import time

def test_model_quality():
    """Comprehensive test of EmbeddingGemma model quality."""
    
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    vector_store = EnhancedVectorStore(
        collection_name="books_collection",
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    print("🧪 Model Quality Assessment")
    print("=" * 60)
    
    # Test different types of queries
    test_queries = [
        {
            "query": "Napoleon Bonaparte emperor France",
            "description": "Historical figure search",
            "expected_similarity": 0.6
        },
        {
            "query": "French countryside landscape rural",
            "description": "Geographic/scenic content",
            "expected_similarity": 0.5
        },
        {
            "query": "travel journey experiences road",
            "description": "Travel-related content", 
            "expected_similarity": 0.6
        },
        {
            "query": "political upheaval revolution changes",
            "description": "Political content",
            "expected_similarity": 0.5
        },
        {
            "query": "Paris city streets buildings",
            "description": "Urban descriptions",
            "expected_similarity": 0.5
        }
    ]
    
    overall_performance = []
    
    for test in test_queries:
        print(f"\n🔍 Testing: {test['description']}")
        print(f"Query: '{test['query']}'")
        print("-" * 50)
        
        start_time = time.time()
        results = vector_store.search(test['query'], n_results=3)
        search_time = time.time() - start_time
        
        similarities = [1 - d for d in results['distances']]
        avg_similarity = sum(similarities) / len(similarities)
        max_similarity = max(similarities)
        
        print(f"Search time: {search_time:.3f}s")
        print(f"Average similarity: {avg_similarity:.3f}")
        print(f"Best match similarity: {max_similarity:.3f}")
        print(f"Expected: ≥{test['expected_similarity']}")
        
        # Show top result
        best_doc = results['documents'][0]
        best_metadata = results['metadatas'][0]
        chunk_idx = best_metadata.get('chunk_index', '?')
        
        print(f"\nBest match (Chunk {chunk_idx}):")
        print(f"'{best_doc[:150]}{'...' if len(best_doc) > 150 else ''}'")
        
        # Quality assessment
        if max_similarity >= test['expected_similarity']:
            quality = "✅ GOOD"
        elif max_similarity >= test['expected_similarity'] - 0.1:
            quality = "⚠️ OK"
        else:
            quality = "❌ POOR"
        
        print(f"Assessment: {quality}")
        overall_performance.append(max_similarity)
    
    # Overall summary
    print(f"\n📊 Overall Performance Summary")
    print("=" * 60)
    
    avg_performance = sum(overall_performance) / len(overall_performance)
    print(f"Average best similarity: {avg_performance:.3f}")
    print(f"Range: {min(overall_performance):.3f} - {max(overall_performance):.3f}")
    
    if avg_performance >= 0.6:
        overall_rating = "🌟 EXCELLENT - Model performs very well"
    elif avg_performance >= 0.5:
        overall_rating = "✅ GOOD - Model performs adequately" 
    elif avg_performance >= 0.4:
        overall_rating = "⚠️ FAIR - Model has some issues"
    else:
        overall_rating = "❌ POOR - Model needs improvement"
    
    print(f"\nOverall Rating: {overall_rating}")
    
    # Performance benchmarks
    good_queries = sum(1 for score in overall_performance if score >= 0.5)
    print(f"Queries with good results (≥0.5): {good_queries}/{len(overall_performance)}")
    
    return avg_performance

def test_semantic_understanding():
    """Test semantic relationship understanding."""
    
    load_dotenv()
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    
    vector_store = EnhancedVectorStore(
        collection_name="books_collection", 
        persist_directory="./data/chroma_db",
        embedding_service_type="gemma",
        hf_token=hf_token
    )
    
    print(f"\n🧠 Semantic Understanding Test")
    print("=" * 60)
    
    # Test semantic relationships
    semantic_pairs = [
        ("Napoleon", "emperor"),
        ("countryside", "rural"),
        ("journey", "travel"),
        ("France", "French")
    ]
    
    for term1, term2 in semantic_pairs:
        print(f"\n🔗 Testing semantic relationship: '{term1}' ↔ '{term2}'")
        
        results1 = vector_store.search(term1, n_results=5)
        results2 = vector_store.search(term2, n_results=5)
        
        # Check for overlap in top results
        chunks1 = set(m.get('chunk_index') for m in results1['metadatas'])
        chunks2 = set(m.get('chunk_index') for m in results2['metadatas'])
        
        overlap = chunks1.intersection(chunks2)
        overlap_percentage = len(overlap) / min(len(chunks1), len(chunks2)) * 100
        
        print(f"Overlapping chunks: {len(overlap)}/5 ({overlap_percentage:.0f}%)")
        
        if overlap_percentage >= 40:
            semantic_quality = "✅ GOOD semantic understanding"
        elif overlap_percentage >= 20:
            semantic_quality = "⚠️ FAIR semantic understanding"
        else:
            semantic_quality = "❌ POOR semantic understanding"
            
        print(f"Assessment: {semantic_quality}")

if __name__ == "__main__":
    overall_score = test_model_quality()
    test_semantic_understanding()
    
    print(f"\n🎯 Final Assessment:")
    print("=" * 60)
    if overall_score >= 0.6:
        print("Your EmbeddingGemma model is performing EXCELLENTLY! 🌟")
    elif overall_score >= 0.5:
        print("Your EmbeddingGemma model is performing WELL! ✅")
    elif overall_score >= 0.4:
        print("Your EmbeddingGemma model is performing ADEQUATELY ⚠️")
    else:
        print("Your EmbeddingGemma model needs improvement ❌")