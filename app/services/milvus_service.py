from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
import numpy as np
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class MilvusService:
    def __init__(
        self,
        host: str = "localhost",
        port: str = "19530",
        collection_name: str = "product_embeddings",
        dimension: int = 384
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dimension = dimension
        self._connect()
        self._init_collection()

    def _connect(self):
        try:
            connections.connect(host=self.host, port=self.port)
            logger.info(f"Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise

    def _init_collection(self):
        if utility.has_collection(self.collection_name):
            self.collection = Collection(name=self.collection_name)
            logger.info(f"Collection {self.collection_name} already exists")
        else:
            self._create_collection()
        self.collection.load()

    def _create_collection(self):
        fields = [
            FieldSchema(name="product_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=4096),
        ]
        schema = CollectionSchema(fields=fields)
        self.collection = Collection(name=self.collection_name, schema=schema)
        logger.info(f"Created collection {self.collection_name}")

        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        self.collection.create_index(field_name="embedding", index_params=index_params)
        logger.info(f"Created index for collection {self.collection_name}")

    def insert_products(self, products: List[Dict[str, Any]]) -> List[int]:
        if not products:
            return []
        entities = [
            [p["product_id"] for p in products],
            [p["embedding"] for p in products],
            [p.get("category", "") for p in products],
            [p.get("text_content", "") for p in products],
        ]
        result = self.collection.insert(entities)
        logger.info(f"Inserted {len(products)} products into Milvus")
        return result.primary_keys

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        category_filter: Optional[str] = None,
        output_fields: List[str] = None
    ) -> List[Dict[str, Any]]:
        if output_fields is None:
            output_fields = ["product_id", "category"]
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        expr = None
        if category_filter:
            expr = f'category == "{category_filter}"'
        results = self.collection.search(
            data=[query_vector],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=output_fields
        )
        hits = []
        for hit in results[0]:
            hit_data = {"product_id": hit.entity.get("product_id"), "score": hit.score}
            for field in output_fields:
                if field not in ["product_id"]:
                    hit_data[field] = hit.entity.get(field)
            hits.append(hit_data)
        return hits

    def delete_by_product_ids(self, product_ids: List[str]):
        if not product_ids:
            return
        expr = f'product_id in ["' + '","'.join(product_ids) + '"]'
        self.collection.delete(expr)
        logger.info(f"Deleted {len(product_ids)} products from Milvus")

    def get_collection_stats(self) -> Dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "num_entities": self.collection.num_entities,
            "schema": self.collection.schema,
        }

    def flush(self):
        self.collection.flush()

    def drop_collection(self):
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            logger.info(f"Dropped collection {self.collection_name}")

    def close(self):
        connections.disconnect(alias="default")
