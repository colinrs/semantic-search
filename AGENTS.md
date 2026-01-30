# AGENTS.md - Semantic Search Project Guidelines

This document provides guidelines for AI agents working on this codebase.

## Project Overview

Semantic Search API using Flask, Milvus (vector database), Elasticsearch, and Redis. The service provides semantic search capabilities for e-commerce products.

## Build & Development Commands

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Application (Development)
```bash
FLASK_ENV=development python3 -m flask run --host=0.0.0.0 --port=5000
```

### Run with Gunicorn (Production)
```bash
gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 app:create_app()
```

### Docker Services
```bash
# Start infrastructure (Milvus, Elasticsearch, Redis, etcd, MinIO)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop all services
docker-compose down
```

## Testing Commands

### Run All Tests
```bash
pytest
```

### Run Single Test File
```bash
pytest tests/test_services.py
```

### Run Single Test Class
```bash
pytest tests/test_services.py::TestEmbeddingService
```

### Run Single Test
```bash
pytest tests/test_services.py::TestEmbeddingService::test_encode_single_text
```

### Run with Coverage
```bash
pytest --cov=app --cov-report=term-missing
```

### Test Options
```bash
pytest -v --tb=short    # Verbose output with short traceback
pytest -x               # Stop on first failure
```

## Code Style Guidelines

### Naming Conventions
- **Variables & Functions**: `snake_case` (e.g., `embedding_service`, `search_products`)
- **Classes**: `PascalCase` (e.g., `MilvusService`, `SearchRequest`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `MILVUS_PORT`, `SEARCH_TOP_K`)
- **Private Methods/Attributes**: Leading underscore (e.g., `_connect()`, `_init_collection`)

### Type Annotations
- All function parameters and return types must have type hints
- Use `typing` module for complex types: `List`, `Dict`, `Any`, `Optional`
- Example:
```python
from typing import List, Dict, Any, Optional

def search(
    self,
    query: str,
    limit: int = 20,
    filters: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
```

### Imports
- Order: Standard library → Third-party → Local application
- Separate groups with blank lines
- Sort alphabetically within groups
```python
import hashlib
import json
import logging
from typing import List, Dict, Any

import numpy as np
from flask import Blueprint, request, jsonify

from app.config import get_config
from app.services.embedding_service import EmbeddingService
```

### Error Handling
- Use try/except with specific exception types
- Log errors with descriptive messages
- Return consistent error responses
- Example:
```python
try:
    result = self.collection.search(...)
    return result
except Exception as e:
    logger.error(f"Search error: {e}")
    return {"error": str(e)}, 500
```

### Flask Routes
- Use Blueprint with URL prefix
- Validate requests with Pydantic models
- Return consistent JSON format:
```json
{
    "code": 0,
    "message": "success",
    "data": {...}
}
```

### Configuration
- Use environment variables via `python-dotenv`
- Support multiple environments: development, production, testing
- Use `Config` class with environment-specific subclasses

### Documentation
- Complex logic requires comments (avoid obvious comments)
- Docstrings for public classes and functions
- API endpoints documented in docstrings

### Project Structure
```
semantic-search/
├── app/
│   ├── __init__.py           # Flask app factory
│   ├── config.py             # Configuration classes
│   ├── api/
│   │   ├── routes.py         # Flask endpoints
│   │   └── validators.py     # Pydantic models
│   ├── models/
│   │   └── product.py        # Data models
│   └── services/
│       ├── embedding_service.py
│       ├── milvus_service.py
│       ├── elasticsearch_service.py
│       ├── redis_service.py
│       ├── search_service.py
│       └── index_service.py
├── tests/
│   ├── test_services.py      # Unit tests
│   └── test_api.py           # API tests
├── scripts/
│   └── init_milvus.py
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── pytest.ini
```

### Third-Party Libraries
- **Flask**: Web framework
- **Pymilvus**: Milvus client (vector database)
- **Elasticsearch**: Elasticsearch client (search engine)
- **Sentence-Transformers**: SBERT embeddings (all-MiniLM-L6-v2)
- **Redis**: Caching
- **Pydantic**: Request validation
- **Pytest**: Testing framework

### Key Configuration
- Milvus port: 19530
- Elasticsearch port: 9200
- Redis port: 6379
- Embedding dimension: 384 (all-MiniLM-L6-v2)
- Default search limit: 20
