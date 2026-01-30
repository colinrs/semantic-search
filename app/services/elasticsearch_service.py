from elasticsearch import Elasticsearch
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ElasticsearchService:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        index_name: str = "products",
        scheme: str = "http"
    ):
        self.host = host
        self.port = port
        self.index_name = index_name
        self.es = Elasticsearch(
            hosts=[{"host": host, "port": port, "scheme": scheme}]
        )
        self._init_index()
        logger.info(f"Connected to Elasticsearch at {host}:{port}")

    def _init_index(self):
        if not self.es.indices.exists(index=self.index_name):
            mapping = {
                "properties": {
                    "product_id": {"type": "keyword"},
                    "name": {"type": "text", "analyzer": "standard"},
                    "description": {"type": "text", "analyzer": "standard"},
                    "category": {"type": "keyword"},
                    "price": {"type": "float"},
                    "stock": {"type": "integer"},
                    "margin": {"type": "float"},
                    "is_new": {"type": "boolean"},
                    "popularity": {"type": "integer"},
                    "image_url": {"type": "keyword"},
                    "created_at": {"type": "date"},
                    "updated_at": {"type": "date"},
                }
            }
            self.es.indices.create(index=self.index_name, body={"mappings": mapping})
            logger.info(f"Created index {self.index_name}")

    def index_product(self, product: Dict[str, Any]) -> Dict[str, Any]:
        result = self.es.index(index=self.index_name, id=product["product_id"], body=product)
        return result

    def bulk_index(self, products: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not products:
            return {"indexed": 0, "errors": 0}
        operations = []
        for product in products:
            operations.append({"index": {"_index": self.index_name, "_id": product["product_id"]}})
            operations.append(product)
        result = self.es.bulk(body=operations, refresh=True)
        errors = sum(1 for item in result.get("items", []) if item.get("index", {}).get("error"))
        logger.info(f"Bulk indexed {len(products)} products, errors: {errors}")
        return {"indexed": len(products) - errors, "errors": errors}

    def search(
        self,
        query: str = None,
        filters: Dict[str, Any] = None,
        offset: int = 0,
        limit: int = 20,
        sort_by: str = "popularity",
        sort_order: str = "desc"
    ) -> Dict[str, Any]:
        must = []
        should = []
        filter_clauses = []

        if query:
            must.append({
                "multi_match": {
                    "query": query,
                    "fields": ["name^3", "description^2", "tags"],
                    "type": "best_fields",
                    "fuzziness": "AUTO"
                }
            })

        if filters:
            if filters.get("category"):
                filter_clauses.append({"term": {"category": filters["category"]}})
            if filters.get("price_range"):
                price_range = filters["price_range"]
                range_query = {"range": {"price": {}}}
                if price_range.get("min") is not None:
                    range_query["range"]["price"]["gte"] = price_range["min"]
                if price_range.get("max") is not None:
                    range_query["range"]["price"]["lte"] = price_range["max"]
                filter_clauses.append(range_query)
            if filters.get("in_stock"):
                filter_clauses.append({"range": {"stock": {"gt": 0}}})

        body = {
            "query": {
                "function_score": {
                    "query": {
                        "bool": {
                            "must": must if must else [{"match_all": {}}],
                            "should": should,
                            "filter": filter_clauses if filter_clauses else []
                        }
                    },
                    "functions": [
                        {"field_value_factor": {"field": "popularity", "factor": 0.1, "modifier": "log1p", "missing": 1}},
                        {"field_value_factor": {"field": "margin", "factor": 0.05, "modifier": "sqrt", "missing": 1}},
                        {"filter": {"term": {"is_new": True}}, "weight": 1.2}
                    ],
                    "score_mode": "sum",
                    "boost_mode": "multiply"
                }
            },
            "from": offset,
            "size": limit,
            "sort": [{sort_by: {"order": sort_order}}],
            "highlight": {
                "fields": {"name": {}, "description": {}}
            }
        }

        result = self.es.search(index=self.index_name, body=body)
        hits = []
        for hit in result["hits"]["hits"]:
            product = hit["_source"]
            product["_score"] = hit["_score"]
            product["_id"] = hit["_id"]
            if "highlight" in hit:
                product["_highlights"] = hit["highlight"]
            hits.append(product)

        return {
            "total": result["hits"]["total"]["value"],
            "products": hits
        }

    def get_product(self, product_id: str) -> Dict[str, Any]:
        try:
            result = self.es.get(index=self.index_name, id=product_id)
            return result["_source"]
        except Exception:
            return None

    def delete_by_product_ids(self, product_ids: List[str]):
        if not product_ids:
            return
        for product_id in product_ids:
            try:
                self.es.delete(index=self.index_name, id=product_id)
            except Exception as e:
                logger.warning(f"Failed to delete product {product_id}: {e}")
        logger.info(f"Deleted {len(product_ids)} products from Elasticsearch")

    def update_product(self, product_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        result = self.es.update(index=self.index_name, id=product_id, body={"doc": updates})
        return result

    def get_index_stats(self) -> Dict[str, Any]:
        stats = self.es.indices.stats(index=self.index_name)
        return {
            "docs_count": stats["indices"][self.index_name]["primaries"]["docs"]["count"],
            "size_in_bytes": stats["indices"][self.index_name]["primaries"]["store"]["size_in_bytes"],
        }
