# Vector Database Demo

A comprehensive vector database demo project showcasing semantic search capabilities using ChromaDB with local embedding models.

## 🚀 Features

- **High-Quality Embeddings**: EmbeddingGemma (768-dim) for superior semantic understanding
- **Local Processing**: No API costs, completely offline operation
- **Book Ingestion**: Process and chunk large texts from Project Gutenberg
- **Semantic Search**: Find relevant content using natural language queries
- **Full Text Display**: Complete chunk content, not just previews
- **Persistent Storage**: ChromaDB with automatic data persistence

## 🛠️ Tech Stack

- **Vector Database**: ChromaDB (file-based, persistent)
- **Embedding Model**: EmbeddingGemma (google/embeddinggemma-300m) - 768 dimensions
- **Language**: Python 3.11+
- **Dependency Management**: Poetry
- **Text Processing**: Custom chunking with separator filtering

## 📦 Installation

1. **Clone and setup**:
```bash
cd vectorDB_demo
poetry install
```

2. **Configure HuggingFace token** (for EmbeddingGemma):
```bash
echo "HUGGINGFACE_TOKEN=your_token_here" > .env
```

3. **Test the setup**:
```bash
cd src
poetry run python ingest_book.py ../data/book.txt
```

## 🎯 Quick Start

### Book Ingestion
```bash
cd src
poetry run python ingest_book.py ../data/book.txt
```

### Book Ingestion and Search
```bash
cd src

# Ingest a book (uses EmbeddingGemma by default)
poetry run python ingest_book.py ../data/book.txt

# Search the book
poetry run python ingest_book.py search books_collection "Napoleon Bonaparte"

# Full text search with detailed results
poetry run python search_full.py "French countryside" 3

# Get specific chunk by index
poetry run python get_chunk.py 42
```

### Model Comparison
```bash
cd src

# Compare both models on sample data
poetry run python compare_two_models.py compare

# Compare models on book content
poetry run python compare_two_models.py book ../data/book.txt
```

## 📚 Included Content

The demo includes "Travels in France during the years 1814-15" by Sir Archibald Alison and Patrick Fraser Tytler:
- **709 searchable chunks** (after filtering)
- **Rich historical content** about Napoleon-era France
- **Travel narratives** and cultural observations
- **Political commentary** and social analysis

## 🔍 Search Examples

**Travel experiences:**
```bash
poetry run python search_full.py "journey through Kent countryside" 2
```

**Historical figures:**
```bash
poetry run python search_full.py "Napoleon Bonaparte French emperor" 3
```

**Cultural observations:**
```bash
poetry run python search_full.py "French character manners society" 2
```

## 🏗️ Project Structure

```
vectorDB_demo/
├── src/
│   ├── gemma_embedding_service.py    # EmbeddingGemma wrapper  
│   ├── enhanced_vector_store.py      # ChromaDB interface
│   ├── text_processor.py             # Text chunking and filtering
│   ├── ingest_book.py                # Book ingestion and search
│   ├── search_full.py                # Full text search interface
│   ├── get_chunk.py                  # Direct chunk retrieval
│   └── debug_search.py               # Database debugging tools
├── data/
│   ├── book.txt                      # Sample book text
│   └── chroma_db/                    # ChromaDB storage (auto-created)
├── pyproject.toml                    # Poetry dependencies
├── .env                              # Environment variables
└── README.md                         # This file
```

## ⚙️ Configuration

### Environment Variables
- `HUGGINGFACE_TOKEN`: Required for EmbeddingGemma model access

### Basic Usage
```bash
# Ingest a book
poetry run python ingest_book.py book.txt

# Search the book
poetry run python ingest_book.py search books_collection "your query"
```

## 📊 Performance

- **Embedding Dimension**: 768 (high quality semantic understanding)
- **Search Speed**: ~0.04s per query
- **Ingestion Speed**: ~4s per 200 chunks
- **Cost**: Free (local processing only)

## 🔧 Advanced Usage

### Custom Text Processing
```python
from text_processor import TextProcessor

processor = TextProcessor(chunk_size=800, chunk_overlap=150)
chunks, metadata = processor.process_book_file("book.txt", "paragraphs")
```

### Direct Vector Store Usage
```python
from enhanced_vector_store import EnhancedVectorStore

store = EnhancedVectorStore(
    collection_name="my_collection",
    embedding_service_type="gemma",
    hf_token="your_token"
)

# Add documents
store.add_texts(["Document 1", "Document 2"])

# Search
results = store.search("query", n_results=5)
```

### Metadata Filtering
```python
# Search within specific categories
results = store.search(
    "query", 
    n_results=5,
    where={"category": "History"}
)
```

## 🛡️ Data Privacy

- **Completely local**: All processing happens on your machine
- **No API calls**: EmbeddingGemma runs locally (after initial model download)
- **Persistent storage**: Data saved to local ChromaDB files
- **No telemetry**: No data sent to external services

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test with both embedding models
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **ChromaDB** team for the excellent vector database
- **Google** for the EmbeddingGemma model
- **Sentence-Transformers** team for the embedding library
- **Project Gutenberg** for the sample book content