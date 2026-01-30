from app.services.embedding_service import EmbeddingService
from app.services.milvus_service import MilvusService
from app.services.elasticsearch_service import ElasticsearchService
from app.services.redis_service import RedisService
from app.config import Config
import numpy as np
from typing import List, Dict, Any, Optional
import logging
import hashlib
import json
import time

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        milvus_service: MilvusService,
        es_service: ElasticsearchService,
        redis_service: RedisService,
        config: Config
    ):
        self.embedding_service = embedding_service
        self.milvus_service = milvus_service
        self.es_service = es_service
        self.redis_service = redis_service
        self.config = config

    def search(
        self,
        query: str,
        limit: int = 20,
        offset: int = 0,
        filters: Dict[str, Any] = None,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        start_time = time.time()
        cache_key = self._get_cache_key(query, limit, offset, filters)

        if use_cache:
            cached_result = self.redis_service.get(cache_key)
            if cached_result:
                cached_result["from_cache"] = True
                return cached_result

        query_vector = self.embedding_service.encode_text(query)
        query_vector = np.array(query_vector[0], dtype=np.float32)
        milvus_results = self.milvus_service.search(
            query_vector=query_vector,
            top_k=self.config.SEARCH_TOP_K,
            category_filter=filters.get("category") if filters else None
        )

        product_ids = [hit["product_id"] for hit in milvus_results]
        if not product_ids:
            result = {"total": 0, "products": [], "processing_time_ms": 0}
            if use_cache:
                self.redis_service.set(cache_key, result)
            return result

        es_results = self.es_service.search(
            query=None,
            filters=filters,
            offset=0,
            limit=limit,
            sort_by="popularity"
        )

        product_map = {p["product_id"]: p for p in es_results["products"]}
        scored_products = []
        for hit in milvus_results:
            product_id = hit["product_id"]
            if product_id in product_map:
                product = product_map[product_id]
                product["semantic_score"] = hit["score"]
                scored_products.append(product)

        scored_products.sort(key=lambda x: x.get("semantic_score", 0), reverse=True)
        scored_products = scored_products[offset:offset + limit]

        for product in scored_products:
            product.pop("semantic_score", None)

        end_time = time.time()
        processing_time_ms = int((end_time - start_time) * 1000)

        result = {
            "total": len(scored_products),
            "products": scored_products,
            "processing_time_ms": processing_time_ms
        }

        if use_cache:
            self.redis_service.set(cache_key, result)

        return result

    def _get_cache_key(self, query: str, limit: int, offset: int, filters: Dict[str, Any] = None) -> str:
        key_data = {
            "query": query,
            "limit": limit,
            "offset": offset,
            "filters": filters or {}
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return f"search:{hashlib.md5(key_str.encode()).hexdigest()}"

    def get_product(self, product_id: str) -> Dict[str, Any]:
        return self.es_service.get_product(product_id)
