from app.services.image_embedding_service import ImageEmbeddingService
from app.services.milvus_service import MilvusService
from app.services.elasticsearch_service import ElasticsearchService
from app.services.redis_service import RedisService
from app.config import Config
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
import numpy as np
from typing import List, Dict, Any, Optional, Union
from PIL import Image
import logging
import hashlib
import json
import time

logger = logging.getLogger(__name__)

# 图像向量 Collection 名称
IMAGE_COLLECTION_NAME = "product_image_embeddings"
IMAGE_DIMENSION = 512  # CLIP ViT-Base 输出维度


class ImageMilvusService:
    """图像向量专用的 Milvus 服务"""

    def __init__(
        self,
        host: str = "localhost",
        port: str = "19530",
        collection_name: str = IMAGE_COLLECTION_NAME,
        dimension: int = IMAGE_DIMENSION
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dimension = dimension
        self._connect()
        self._init_collection()

    def _connect(self):
        try:
            connections.connect(host=self.host, port=self.port, alias="image_search")
            logger.info(f"Image search connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            # 如果已连接，忽略错误
            if "already exist" not in str(e).lower():
                logger.error(f"Failed to connect to Milvus: {e}")
                raise

    def _init_collection(self):
        if utility.has_collection(self.collection_name):
            self.collection = Collection(name=self.collection_name)
            logger.info(f"Image collection {self.collection_name} already exists")
        else:
            self._create_collection()
        self.collection.load()

    def _create_collection(self):
        fields = [
            FieldSchema(name="product_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="image_embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="image_url", dtype=DataType.VARCHAR, max_length=1024),
        ]
        schema = CollectionSchema(fields=fields, description="Product image embeddings for visual search")
        self.collection = Collection(name=self.collection_name, schema=schema)
        logger.info(f"Created image collection {self.collection_name}")

        # 创建 IVF_FLAT 索引
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        self.collection.create_index(field_name="image_embedding", index_params=index_params)
        logger.info(f"Created index for image collection {self.collection_name}")

    def insert_images(self, products: List[Dict[str, Any]]) -> List[str]:
        """插入商品图像向量"""
        if not products:
            return []
        entities = [
            [p["product_id"] for p in products],
            [p["image_embedding"] for p in products],
            [p.get("category", "") for p in products],
            [p.get("image_url", "") for p in products],
        ]
        result = self.collection.insert(entities)
        logger.info(f"Inserted {len(products)} image embeddings into Milvus")
        return result.primary_keys

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        category_filter: Optional[str] = None,
        output_fields: List[str] = None
    ) -> List[Dict[str, Any]]:
        """图像向量搜索"""
        if output_fields is None:
            output_fields = ["product_id", "category", "image_url"]
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        expr = None
        if category_filter:
            expr = f'category == "{category_filter}"'

        results = self.collection.search(
            data=[query_vector],
            anns_field="image_embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=output_fields
        )

        hits = []
        for hit in results[0]:
            hit_data = {
                "product_id": hit.entity.get("product_id"),
                "score": hit.score,
                "image_url": hit.entity.get("image_url"),
                "category": hit.entity.get("category")
            }
            hits.append(hit_data)
        return hits

    def delete_by_product_ids(self, product_ids: List[str]):
        if not product_ids:
            return
        expr = f'product_id in ["' + '","'.join(product_ids) + '"]'
        self.collection.delete(expr)
        logger.info(f"Deleted {len(product_ids)} image embeddings from Milvus")

    def get_collection_stats(self) -> Dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "num_entities": self.collection.num_entities,
        }

    def flush(self):
        self.collection.flush()


class ImageSearchService:
    """图像搜索服务"""

    def __init__(
        self,
        image_embedding_service: ImageEmbeddingService,
        image_milvus_service: ImageMilvusService,
        es_service: ElasticsearchService,
        redis_service: RedisService,
        config: Config
    ):
        self.image_embedding_service = image_embedding_service
        self.image_milvus_service = image_milvus_service
        self.es_service = es_service
        self.redis_service = redis_service
        self.config = config

    def search_by_image(
        self,
        image: Union[Image.Image, bytes, str],
        limit: int = 20,
        offset: int = 0,
        filters: Dict[str, Any] = None,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        通过图片搜索相似商品
        
        Args:
            image: 上传的图片 (PIL Image, bytes, 或 base64)
            limit: 返回数量
            offset: 偏移量
            filters: 过滤条件
            use_cache: 是否使用缓存
        
        Returns:
            搜索结果
        """
        start_time = time.time()

        # 1. 图像向量化
        image_vector = self.image_embedding_service.encode_image(image)
        image_vector = np.array(image_vector, dtype=np.float32)

        # 2. 生成缓存 key（基于向量哈希）
        cache_key = self._get_image_cache_key(image_vector, limit, offset, filters)

        if use_cache:
            cached_result = self.redis_service.get(cache_key)
            if cached_result:
                cached_result["from_cache"] = True
                return cached_result

        # 3. Milvus 图像向量搜索
        category_filter = filters.get("category") if filters else None
        milvus_results = self.image_milvus_service.search(
            query_vector=image_vector,
            top_k=min(limit + offset + 50, 100),  # 多取一些用于过滤
            category_filter=category_filter
        )

        if not milvus_results:
            result = {"total": 0, "products": [], "processing_time_ms": 0, "search_type": "image"}
            return result

        # 4. 从 ES 获取商品详情
        product_ids = [hit["product_id"] for hit in milvus_results]
        products = self._get_products_from_es(product_ids, filters)

        # 5. 合并分数并排序
        scored_products = []
        milvus_score_map = {hit["product_id"]: hit["score"] for hit in milvus_results}

        for product in products:
            pid = product["product_id"]
            if pid in milvus_score_map:
                product["visual_similarity"] = round(milvus_score_map[pid], 4)
                scored_products.append(product)

        # 按视觉相似度排序
        scored_products.sort(key=lambda x: x.get("visual_similarity", 0), reverse=True)

        # 分页
        scored_products = scored_products[offset:offset + limit]

        end_time = time.time()
        processing_time_ms = int((end_time - start_time) * 1000)

        result = {
            "total": len(scored_products),
            "products": scored_products,
            "processing_time_ms": processing_time_ms,
            "search_type": "image"
        }

        if use_cache:
            self.redis_service.set(cache_key, result, ttl=60)  # 图像搜索缓存 60 秒

        return result

    def search_by_text_clip(
        self,
        query: str,
        limit: int = 20,
        offset: int = 0,
        filters: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        使用 CLIP 文本编码进行跨模态搜索
        （用文字搜索视觉相似的商品）
        """
        start_time = time.time()

        # 使用 CLIP 编码文本
        text_vector = self.image_embedding_service.encode_text(query)[0]
        text_vector = np.array(text_vector, dtype=np.float32)

        # 在图像向量库中搜索
        category_filter = filters.get("category") if filters else None
        milvus_results = self.image_milvus_service.search(
            query_vector=text_vector,
            top_k=min(limit + offset + 50, 100),
            category_filter=category_filter
        )

        if not milvus_results:
            return {"total": 0, "products": [], "processing_time_ms": 0, "search_type": "text_to_image"}

        # 获取商品详情
        product_ids = [hit["product_id"] for hit in milvus_results]
        products = self._get_products_from_es(product_ids, filters)

        # 合并分数
        scored_products = []
        milvus_score_map = {hit["product_id"]: hit["score"] for hit in milvus_results}

        for product in products:
            pid = product["product_id"]
            if pid in milvus_score_map:
                product["visual_similarity"] = round(milvus_score_map[pid], 4)
                scored_products.append(product)

        scored_products.sort(key=lambda x: x.get("visual_similarity", 0), reverse=True)
        scored_products = scored_products[offset:offset + limit]

        end_time = time.time()

        return {
            "total": len(scored_products),
            "products": scored_products,
            "processing_time_ms": int((end_time - start_time) * 1000),
            "search_type": "text_to_image"
        }

    def _get_products_from_es(self, product_ids: List[str], filters: Dict[str, Any] = None) -> List[Dict]:
        """从 ES 批量获取商品详情"""
        products = []
        for pid in product_ids:
            product = self.es_service.get_product(pid)
            if product:
                # 应用过滤条件
                if filters:
                    if filters.get("price_range"):
                        price = product.get("price", 0)
                        min_price = filters["price_range"].get("min", 0)
                        max_price = filters["price_range"].get("max", float("inf"))
                        if not (min_price <= price <= max_price):
                            continue
                    if filters.get("in_stock") and product.get("stock", 0) <= 0:
                        continue
                products.append(product)
        return products

    def _get_image_cache_key(
        self,
        image_vector: np.ndarray,
        limit: int,
        offset: int,
        filters: Dict[str, Any] = None
    ) -> str:
        """生成图像搜索缓存 key"""
        # 使用向量的哈希作为 key
        vector_hash = hashlib.md5(image_vector.tobytes()).hexdigest()[:16]
        key_data = {
            "vector_hash": vector_hash,
            "limit": limit,
            "offset": offset,
            "filters": filters or {}
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return f"image_search:{hashlib.md5(key_str.encode()).hexdigest()}"
