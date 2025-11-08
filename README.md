# RAG Vector Stores Demo

This repository demonstrates the implementation and usage of different vector databases for Retrieval-Augmented Generation (RAG) applications. It showcases two popular vector store implementations: **Chroma** and **FAISS**.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Scripts](#scripts)
- [Usage Examples](#usage-examples)
- [Key Concepts](#key-concepts)
- [Comparison: Chroma vs FAISS](#comparison-chroma-vs-faiss)
- [Dataset](#dataset)
- [Contributing](#contributing)

## 🔍 Overview

This project demonstrates various vector database operations including:
- Document embedding and storage
- Similarity search with scores
- Metadata filtering
- Document updates and modifications
- Performance comparisons between different vector stores

## ✨ Features

### Chroma Implementation (`chroma_db_demo.py`)
- ✅ Persistent vector storage
- ✅ Similarity search with confidence scores
- ✅ Metadata filtering (by league, country, etc.)
- ✅ Document updates and real-time modifications
- ✅ Collection management (create, clear, delete)

### FAISS Implementation (`faiss_db_demo.py`)
- ✅ High-performance vector search using Facebook AI Similarity Search
- ✅ Similarity search with confidence scores
- ✅ Metadata filtering capabilities
- ✅ Document updates and modifications
- ✅ Persistent storage with pickle serialization

## 🛠 Prerequisites

- Python 3.8+
- OpenAI API key
- Virtual environment (recommended)

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd RAG_Vector_Store
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .\.venv\Scripts\activate
   # Linux/Mac
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## 📄 Scripts

### 1. `chroma_db_demo.py`
Complete demonstration of Chroma vector database functionality.

**Key Features:**
- Document embedding using OpenAI embeddings
- Similarity search with top-k results
- Metadata filtering (La Liga clubs, English clubs)
- Document updates (Liverpool → Juventus replacement)
- Before/after search comparisons

### 2. `faiss_db_demo.py`
Complete demonstration of FAISS vector database functionality.

**Key Features:**
- High-performance similarity search
- Metadata filtering with custom logic
- Document persistence using pickle
- Performance-optimized operations
- Same dataset as Chroma for comparison

### 3. `main.py`
Additional utility script for extended functionality.

## 🚀 Usage Examples

### Running Chroma Demo
```bash
python chroma_db_demo.py
```

**Output includes:**
- Initial similarity search results
- Similarity search with confidence scores
- Metadata filtering examples
- Document update demonstrations

### Running FAISS Demo
```bash
python faiss_db_demo.py
```

**Output includes:**
- FAISS index creation and population
- High-performance similarity search
- Metadata filtering with FAISS
- Document modification examples

## 📊 Key Concepts

### Similarity Search
Both implementations demonstrate how to find the most relevant documents based on semantic similarity:

```python
# Query: "Club with most UEFA Champions League titles"
# Expected Results:
# 1. Real Madrid CF (14 titles)
# 2. FC Bayern Munich (6 titles)
# 3. Liverpool FC/Barcelona (6/5 titles)
```

### Metadata Filtering
Filter documents by specific attributes without text queries:

```python
# Filter by league
filter = {"league": "La Liga"}
# Returns: Real Madrid, Barcelona

# Filter by country
filter = {"country": "England"}
# Returns: Liverpool, Manchester United
```

### Document Updates
Dynamic modification of stored documents:

```python
# Before: Liverpool FC (6 Champions League titles)
# After: Juventus FC (2 Champions League titles)
# Impact: Changes similarity search rankings
```

## ⚖️ Comparison: Chroma vs FAISS

| Feature | Chroma | FAISS |
|---------|--------|-------|
| **Ease of Use** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Performance** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Metadata Support** | ⭐⭐⭐⭐⭐ Native | ⭐⭐⭐ Custom Logic |
| **Persistence** | ⭐⭐⭐⭐⭐ Built-in | ⭐⭐⭐ Manual |
| **Memory Usage** | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Scalability** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

### When to Choose Chroma:
- ✅ Rapid prototyping and development
- ✅ Built-in metadata filtering
- ✅ Persistent storage out-of-the-box
- ✅ Smaller to medium datasets
- ✅ LangChain integration

### When to Choose FAISS:
- ✅ High-performance requirements
- ✅ Large-scale datasets (millions of vectors)
- ✅ Memory-efficient operations
- ✅ Custom similarity algorithms
- ✅ Production environments with performance constraints

## 🏈 Dataset

The demo uses a football club dataset with the following documents:

1. **Real Madrid CF** - 14 Champions League titles (Spain, La Liga)
2. **FC Barcelona** - 5 Champions League titles (Spain, La Liga)
3. **Manchester United** - 3 Champions League titles (England, Premier League)
4. **FC Bayern Munich** - 6 Champions League titles (Germany, Bundesliga)
5. **Liverpool FC** - 6 Champions League titles (England, Premier League)
   - *Updated to Juventus FC (2 titles, Italy, Serie A) in demo*

### Document Structure:
```python
Document(
    page_content="Club information with Champions League titles...",
    metadata={
        "club": "Club Name",
        "country": "Country",
        "league": "League Name",
        "valuation": "$X.X billion",
        "followers": "XXX million"
    }
)
```

## 🛠 Key Learnings

### Similarity Search Optimization
- **Problem**: Initial searches returned Bayern Munich before Real Madrid despite fewer titles
- **Solution**: Optimized document content structure to prioritize key information
- **Result**: Factually accurate rankings with high semantic relevance

### Content Structure Best Practices
1. Start documents with most important/searchable information
2. Use consistent phrasing across similar documents
3. Include key metrics early in the content
4. Maintain semantic coherence throughout

### Metadata Strategy
- Use structured metadata for filtering
- Include both categorical and numerical attributes
- Ensure metadata consistency across documents
- Leverage metadata for post-processing and ranking

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add your improvements
4. Write tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License.

## 📞 Support

For questions or issues, please open an issue in the repository or contact the maintainers.

---

**Happy Vector Searching! 🚀**