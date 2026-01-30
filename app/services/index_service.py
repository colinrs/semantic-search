from app.services.embedding_service import EmbeddingService
from app.services.milvus_service import MilvusService
from app.services.elasticsearch_service import ElasticsearchService
from typing import List, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class IndexService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        milvus_service: MilvusService,
        es_service: ElasticsearchService
    ):
        self.embedding_service = embedding_service
        self.milvus_service = milvus_service
        self.es_service = es_service

    def index_products(self, products: List[Dict[str, Any]]) -> Dict[str, int]:
        if not products:
            return {"indexed": 0, "failed": 0}

        logger.info(f"开始索引 {len(products)} 个商品")

        embeddings = self.embedding_service.batch_encode_products(products)

        milvus_entities = []
        for i, product in enumerate(products):
            text_content = self._build_product_text(
                product.get("name", ""),
                product.get("description", ""),
                product.get("tags", [])
            )
            embedding = np.array(embeddings[i], dtype=np.float32)
            milvus_entities.append({
                "product_id": product["product_id"],
                "embedding": embedding,
                "category": product.get("category", ""),
                "text_content": text_content
            })

        self.milvus_service.insert_products(milvus_entities)

        es_docs = []
        for i, product in enumerate(products):
            es_docs.append({
                "product_id": product["product_id"],
                "name": product.get("name", ""),
                "description": product.get("description", ""),
                "category": product.get("category", ""),
                "price": product.get("price", 0),
                "stock": product.get("stock", 0),
                "margin": product.get("margin", 0),
                "is_new": product.get("is_new", False),
                "popularity": product.get("popularity", 0),
                "image_url": product.get("image_url", ""),
            })

        result = self.es_service.bulk_index(es_docs)

        self.milvus_service.flush()

        logger.info(f"完成索引 {len(products)} 个商品，失败: {result.get('errors', 0)}")
        return {"indexed": len(products), "failed": result.get("errors", 0)}

    def delete_products(self, product_ids: List[str]) -> Dict[str, int]:
        if not product_ids:
            return {"deleted": 0}

        self.milvus_service.delete_by_product_ids(product_ids)
        self.es_service.delete_by_product_ids(product_ids)

        logger.info(f"删除 {len(product_ids)} 个商品")
        return {"deleted": len(product_ids)}

    def update_product(self, product_id: str, updates: Dict[str, Any]) -> bool:
        if "name" in updates or "description" in updates or "tags" in updates:
            text_content = self._build_product_text(
                updates.get("name", ""),
                updates.get("description", ""),
                updates.get("tags", [])
            )
            embedding = self.embedding_service.encode_product(
                updates.get("name", ""),
                updates.get("description", ""),
                updates.get("tags", [])
            )
            embedding = np.array(embedding, dtype=np.float32)

            self.milvus_service.delete_by_product_ids([product_id])
            self.milvus_service.insert_products([{
                "product_id": product_id,
                "embedding": embedding,
                "category": updates.get("category", ""),
                "text_content": text_content
            }])

        self.es_service.update_product(product_id, updates)
        self.milvus_service.flush()

        logger.info(f"更新商品 {product_id}")
        return True

    def _build_product_text(self, name: str, description: str, tags: list) -> str:
        parts = [name, description]
        if tags:
            parts.append(" ".join(tags))
        return " ".join(parts)

    def get_stats(self) -> Dict[str, Any]:
        milvus_stats = self.milvus_service.get_collection_stats()
        es_stats = self.es_service.get_index_stats()
        return {
            "milvus": milvus_stats,
            "elasticsearch": es_stats
        }
