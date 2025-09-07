# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a comprehensive vector database demo project that demonstrates semantic search capabilities using ChromaDB with local embedding models. The project showcases:

- High-quality text-to-vector embedding using EmbeddingGemma (768-dim)
- Vector storage and retrieval with persistent ChromaDB
- Advanced text processing with separator filtering
- Full-text semantic search capabilities
- Book ingestion from Project Gutenberg with intelligent chunking
- Model comparison tools for performance analysis

## Technology Stack

- **Vector Database**: ChromaDB (persistent, file-based storage)
- **Embedding Model**: EmbeddingGemma (google/embeddinggemma-300m, 768-dim)
- **Language**: Python 3.11+
- **Dependency Management**: Poetry
- **Authentication**: HuggingFace token required for EmbeddingGemma

## Project Architecture

```
vectorDB_demo/
├── src/
│   ├── __init__.py
│   ├── gemma_embedding_service.py     # EmbeddingGemma wrapper
│   ├── enhanced_vector_store.py       # Multi-model ChromaDB interface
│   ├── text_processor.py              # Advanced text chunking with filtering
│   ├── ingest_book.py                 # Book ingestion and search (primary tool)
│   ├── compare_two_models.py          # Model comparison utilities
│   ├── search_full.py                 # Full-text search interface
│   ├── get_chunk.py                   # Direct chunk retrieval
│   ├── demo.py                        # Basic interactive demo
│   └── debug_search.py                # Database debugging utilities
├── data/
│   ├── book.txt                       # Sample book: "Travels in France 1814-15"
│   └── chroma_db/                     # ChromaDB persistent storage (auto-created)
├── pyproject.toml                     # Poetry dependencies
├── poetry.lock                        # Locked dependencies
├── .env                               # Environment variables (HF token)
└── README.md                          # Comprehensive documentation
```

## Development Setup

1. Install dependencies: `poetry install`
2. Configure HuggingFace token: `echo "HUGGINGFACE_TOKEN=your_token" > .env`
3. Activate virtual environment: `poetry shell` 
4. Test setup: `poetry run python src/compare_two_models.py test`

## Core Components

### EmbeddingGemma Service (`src/gemma_embedding_service.py`)
- High-quality local embedding model (768 dimensions)
- Uses google/embeddinggemma-300m from HuggingFace
- Requires HuggingFace authentication token
- Caches models locally for offline use
- Superior semantic understanding compared to basic models

### Enhanced Vector Store (`src/enhanced_vector_store.py`)
- Uses EmbeddingGemma for high-quality embeddings
- Unified interface for different embedding services
- Automatic model initialization based on type
- Batch processing with progress tracking
- Metadata filtering and search capabilities

### Advanced Text Processor (`src/text_processor.py`)
- Intelligent Project Gutenberg text cleaning
- Removes headers, footers, and separator chunks
- Filters out short, meaningless chunks (headers, "* * *", etc.)
- Configurable chunking by paragraphs or sentences
- Overlap handling for context preservation
- Reports filtering statistics

### Book Ingestion System (`src/ingest_book.py`)
- Primary tool for text ingestion and search
- Defaults to EmbeddingGemma for best quality
- Processes books into 700+ searchable chunks
- Full-text search results display
- Progress tracking during ingestion
- Metadata enrichment with book information

## Essential Commands

### Setup and Testing
- `poetry install` - Install all dependencies
- `poetry run python src/compare_two_models.py test` - Test model availability

### Book Operations (Primary Workflow)
- `poetry run python src/ingest_book.py ../data/book.txt` - Ingest book with EmbeddingGemma
- `poetry run python src/ingest_book.py search books_collection "query"` - Search with full text display
- `poetry run python src/search_full.py "detailed query" 3` - Advanced full-text search
- `poetry run python src/get_chunk.py 42` - Retrieve specific chunk by index

### Model Comparison
- `poetry run python src/compare_two_models.py compare` - Compare models on sample data
- `poetry run python src/compare_two_models.py book ../data/book.txt` - Compare on book content

### Alternative Models
- `poetry run python src/demo.py` - Basic interactive demo with sample documents

## Key Features

### Intelligent Text Processing
- Filters out 20+ separator chunks and headers during ingestion
- Maintains context with configurable chunk overlap
- Preserves meaningful content while removing noise
- Reports processing statistics (filtered chunks, total size)

### High-Quality Search
- EmbeddingGemma provides superior semantic understanding
- 768-dimensional embeddings vs 384 for basic models
- Handles complex queries with better context awareness
- Full-text results display shows complete chunk content

### Multi-Model Support
- Primary: EmbeddingGemma (high quality, local, free after download)
- Automatic dimension compatibility checking
- Easy model switching via command parameters

### Persistent Storage
- ChromaDB maintains data between sessions
- Automatic collection creation and management
- Metadata preservation for filtering and organization
- Easy database cleanup and rebuilding

## Performance Characteristics

| Metric | Value |
|--------|---------|
| Dimensions | 768 |
| Ingestion Speed | ~4s/200 chunks |
| Search Speed | ~0.04s |
| Quality | High |
| Cost | Free (local) |

## Sample Content

The included book "Travels in France during the years 1814-15":
- 709 processed chunks (after filtering)
- Rich historical narrative about Napoleon-era France
- Travel observations and cultural commentary
- Perfect for testing semantic search on historical content

## Common Workflows

### New Book Ingestion
```bash
cd src
poetry run python ingest_book.py /path/to/book.txt my_collection
poetry run python search_full.py "your query" 5
```

### Database Maintenance
```bash
rm -rf data/chroma_db/*  # Clear all data
poetry run python ingest_book.py ../data/book.txt  # Re-ingest
```

### Development Testing
```bash
poetry run python compare_two_models.py test  # Check model status
poetry run python debug_search.py  # Inspect database contents
```

## Important Notes

- ChromaDB enforces embedding dimension compatibility - cannot mix 768-dim and 384-dim embeddings in same collection
- EmbeddingGemma requires initial model download (~300MB) but then works offline
- Text filtering removes ~3% of chunks but significantly improves search quality
- Full-text display shows complete chunk content, not just previews
- All processing is local - no external API calls during normal operation