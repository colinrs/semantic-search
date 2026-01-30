# 技术需求文档 (TRD)
## 项目名称：多模态语义搜索（Multimodal Semantic Search）
**TRD 编号**：TRD-SEARCH-001
**版本**：1.0
**技术栈**：Python + Flask + Milvus + Elasticsearch
**创建时间**：2026-01-07

---

## 1. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client (Web/Mobile)                       │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Flask Web API Layer                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ Search API  │  │ Index API   │  │ Health/Metrics API      │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
            ┌───────────────────┼───────────────────┐
            ▼                   ▼                   ▼
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
    │ Milvus      │    │Elasticsearch│    │  Redis      │
    │ Vector DB   │    │ (Search +   │    │  (Cache)    │
    │             │    │ 二次排序)   │    │             │
    └─────────────┘    └─────────────┘    └─────────────┘
            │                   │
            ▼                   ▼
    ┌─────────────────────────────────────────┐
    │       Embedding Service (SBERT/E5)       │
    │  ┌─────────────────────────────────────┐│
    │  │ Text → Vector (384维)               ││
    │  │ Image → Vector (Phase 2)            ││
    │  └─────────────────────────────────────┘│
    └─────────────────────────────────────────┘
```

## 2. 技术选型

| 组件 | 选型 | 理由 |
|------|------|------|
| Web 框架 | Flask | 轻量、灵活，适合 MVP 快速开发 |
| 向量数据库 | Milvus | 开源、高性能、支持本地部署 |
| 搜索引擎 | Elasticsearch | 强大的全文检索、过滤、二次排序能力 |
| 嵌入模型 | Sentence-BERT (all-MiniLM-L6-v2) | 高效、准确、支持中文 |
| 缓存 | Redis | 缓存查询结果、降低延迟 |
| 部署 | Docker Compose | 本地开发一致性、易于部署 |

## 3. API 设计

### 3.1 语义搜索接口
**Endpoint**: `POST /api/v1/search`
```json
// Request
{
  "query": "适合小户型的舒适沙发",
  "limit": 20,
  "filters": {"category": "sofa", "price_range": {"min": 0, "max": 5000}},
  "offset": 0
}

// Response
{
  "code": 0,
  "message": "success",
  "data": {
    "total": 156,
    "products": [{"id": "SKU12345", "name": "北欧风格小户型沙发", "price": 2999.00, "score": 0.923}],
    "processing_time_ms": 245
  }
}
```

### 3.2 商品索引接口
**Endpoint**: `POST /api/v1/index/products`

### 3.3 健康检查接口
**Endpoint**: `GET /api/v1/health`

## 4. 数据流程

### 4.1 索引流程
```
商品数据 → 文本预处理 → SBERT编码 → Milvus向量存储
                                ↓
                    Elasticsearch文档存储
                                ↓
                    Redis缓存预热（热门商品）
```

### 4.2 搜索流程
```
用户查询 → SBERT编码 → Milvus向量检索(Top 100) 
                        ↓
              Elasticsearch二次排序 + 过滤
                        ↓
              混合排序（语义分数 + 商业权重）
                        ↓
              返回结果 + Redis缓存
```

## 5. 混合排序策略
```python
final_score = 0.5 * semantic_score + 0.3 * bm25_score + 0.2 * business_score
business_score = 0.3 * normalized_stock + 0.3 * normalized_margin + 0.2 * is_new + 0.2 * popularity
```

## 6. 数据库设计

### 6.1 Milvus Collection Schema
| Field | Type | Description |
|-------|------|-------------|
| product_id | VarChar | 商品唯一标识 |
| embedding | FloatVector(384) | SBERT 嵌入向量 |
| category | VarChar | 商品类目 |
| text_content | VarChar | 拼接的搜索文本 |

### 6.2 Elasticsearch Index Mapping
```json
{
  "properties": {
    "product_id": {"type": "keyword"},
    "name": {"type": "text", "analyzer": "ik_max_word"},
    "description": {"type": "text", "analyzer": "ik_max_word"},
    "category": {"type": "keyword"},
    "price": {"type": "float"},
    "stock": {"type": "integer"},
    "margin": {"type": "float"},
    "is_new": {"type": "boolean"},
    "popularity": {"type": "integer"}
  }
}
```

## 7. 性能要求

| 指标 | 要求 |
|------|------|
| 搜索响应时间 (P95) | < 1.2秒 |
| 向量检索耗时 | < 200ms |
| ES 二次排序耗时 | < 150ms |
| 批量索引 (1000 商品) | < 30秒 |
| Milvus 容量 | 支持 100万+ 向量 |
| 并发请求 | 50 QPS |

## 8. 依赖版本
```
flask==3.0.0
pymilvus==2.3.0
elasticsearch==8.11.0
sentence-transformers==2.2.2
redis==5.0.0
gunicorn==21.2.0
pytest==7.4.0
```

## 9. 向量创建实现

### 9.1 SBERT 嵌入模型服务
```python
# app/services/embedding_service.py
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union

class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dimension = 384

    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        return self.model.encode(text, normalize_embeddings=True)

    def encode_product(self, product) -> np.ndarray:
        text_content = f"{product.name} {product.description} {' '.join(product.tags)}"
        return self.encode_text(text_content)[0]

    def batch_encode_products(self, products: List) -> np.ndarray:
        texts = [f"{p.name} {p.description} {' '.join(p.tags)}" for p in products]
        return self.encode_text(texts)
```

### 9.2 Milvus 向量索引服务
```python
# app/services/milvus_service.py
from pymilvus import connections, Collection, FieldSchema, CollectionSchema
from pymilvus.types import DataType
import numpy as np
from typing import List, Dict, Any

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "product_embeddings"
DIMENSION = 384

class MilvusService:
    def __init__(self):
        self._connect()
        self._init_collection()

    def _connect(self):
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)

    def _init_collection(self):
        fields = [
            FieldSchema(name="product_id", dtype=DataType.VARCHAR, is_primary=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=DIMENSION),
            FieldSchema(name="category", dtype=DataType.VARCHAR),
            FieldSchema(name="text_content", dtype=DataType.VARCHAR),
        ]
        schema = CollectionSchema(fields=fields)
        
        if COLLECTION_NAME not in self.get_collection_names():
            self.collection = Collection(name=COLLECTION_NAME, schema=schema)
            index_params = {"metric_type": "COSINE", "index_type": "IVF_FLAT", "params": {"nlist": 1024}}
            self.collection.create_index(field_name="embedding", index_params=index_params)
        else:
            self.collection = Collection(name=COLLECTION_NAME)
        self.collection.load()

    def insert_products(self, products: List[Dict[str, Any]]) -> List[int]:
        entities = [
            [p["product_id"] for p in products],
            [p["embedding"] for p in products],
            [p.get("category", "") for p in products],
            [p.get("text_content", "") for p in products],
        ]
        return self.collection.insert(entities)

    def search(self, query_vector: np.ndarray, top_k: int = 100, category_filter: str = None):
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        expr = f'category == "{category_filter}"' if category_filter else None
        results = self.collection.search(data=[query_vector], anns_field="embedding", 
                                         param=search_params, limit=top_k, expr=expr,
                                         output_fields=["product_id", "category"])
        return [{"product_id": hit.entity.get("product_id"), "score": hit.score} for hit in results[0]]
```

### 9.3 商品索引完整流程
```python
# app/services/index_service.py
from app.services.embedding_service import EmbeddingService
from app.services.milvus_service import MilvusService
from app.services.elasticsearch_service import ElasticsearchService
from app.models.product import Product
from typing import List
import logging

logger = logging.getLogger(__name__)

class IndexService:
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.es_service = ElasticsearchService()

    def index_products(self, products: List[Product]):
        logger.info(f"开始索引 {len(products)} 个商品")
        embeddings = self.embedding_service.batch_encode_products(products)
        
        milvus_entities = [{"product_id": p.id, "embedding": embeddings[i].tolist(), 
                           "category": p.category, "text_content": f"{p.name} {p.description} {' '.join(p.tags)}"}
                          for i, p in enumerate(products)]
        self.milvus_service.insert_products(milvus_entities)
        
        es_docs = [{"product_id": p.id, "name": p.name, "description": p.description,
                    "category": p.category, "price": p.price, "stock": p.stock,
                    "margin": p.margin, "is_new": p.is_new, "popularity": p.popularity}
                   for p in products]
        self.es_service.bulk_index(es_docs)
        logger.info(f"完成索引 {len(products)} 个商品")
```

### 9.4 批量索引脚本
```python
# scripts/init_milvus.py
import argparse
from pymilvus import connections, Collection, utility, FieldSchema, CollectionSchema, DataType
from app.config import MILVUS_HOST, MILVUS_PORT, COLLECTION_NAME

def init_milvus(recreate: bool = False):
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    if recreate and COLLECTION_NAME in utility.list_collections():
        utility.drop_collection(COLLECTION_NAME)
    
    if COLLECTION_NAME not in utility.list_collections():
        fields = [
            FieldSchema(name="product_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=4096),
        ]
        schema = CollectionSchema(fields=fields)
        collection = Collection(name=COLLECTION_NAME, schema=schema)
        index_params = {"metric_type": "COSINE", "index_type": "IVF_FLAT", "params": {"nlist": 1024}}
        collection.create_index(field_name="embedding", index_params=index_params)
        collection.load()
        print("Milvus 初始化完成!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true", help="删除并重建 Collection")
    args = parser.parse_args()
    init_milvus(recreate=args.recreate)
```

## 10. 代码规范

- **命名**: 变量和函数使用 snake_case，类使用 PascalCase，常量使用 UPPER_SNAKE_CASE
- **类型**: 所有函数必须添加类型注解，使用 Python typing 模块
- **错误处理**: 使用自定义业务异常，统一错误响应格式
- **导入**: 标准库 → 第三方库 → 本地模块，空行分隔，按字母排序
- **注释**: 复杂逻辑添加注释，禁用无用注释
- **测试**: pytest 单元测试覆盖率 > 80%，关键路径集成测试
