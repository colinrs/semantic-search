from flask import Blueprint, request, jsonify
from app.api.validators import (
    SearchRequest, IndexRequest, UpdateProductRequest, DeleteRequest,
    ImageSearchRequest, TextToImageSearchRequest, ImageIndexRequest
)
from app.services.search_service import SearchService
from app.services.index_service import IndexService
from app.config import get_config
import logging

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)

# 图像服务缓存（避免重复加载模型）
_image_services_cache = {}


def get_services():
    config = get_config()
    from app.services.embedding_service import EmbeddingService
    from app.services.milvus_service import MilvusService
    from app.services.elasticsearch_service import ElasticsearchService
    from app.services.redis_service import RedisService
    from app.services.search_service import SearchService
    from app.services.index_service import IndexService

    embedding_service = EmbeddingService(config.EMBEDDING_MODEL)
    milvus_service = MilvusService(config.MILVUS_HOST, config.MILVUS_PORT, config.MILVUS_COLLECTION_NAME, config.MILVUS_DIMENSION)
    es_service = ElasticsearchService(config.ELASTICSEARCH_HOST, int(config.ELASTICSEARCH_PORT), config.ELASTICSEARCH_INDEX, config.ES_SCHEME)
    redis_service = RedisService(config.REDIS_HOST, int(config.REDIS_PORT), int(config.REDIS_DB), config.SEARCH_CACHE_TTL)

    search_service = SearchService(embedding_service, milvus_service, es_service, redis_service, config)
    index_service = IndexService(embedding_service, milvus_service, es_service)

    return search_service, index_service


@api_bp.route("/search", methods=["POST"])
def search():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"code": 400, "message": "Request body required", "data": None}), 400

        search_req = SearchRequest(**data)
        search_service, _ = get_services()

        result = search_service.search(
            query=search_req.query,
            limit=search_req.limit,
            offset=search_req.offset,
            filters=search_req.filters or {}
        )

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "total": result.get("total", 0),
                "products": result.get("products", []),
                "processing_time_ms": result.get("processing_time_ms", 0)
            }
        })

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Search error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/index/products", methods=["POST"])
def index_products():
    try:
        data = request.get_json()
        if not data or "products" not in data:
            return jsonify({"code": 400, "message": "Products list required", "data": None}), 400

        index_req = IndexRequest(**data)
        _, index_service = get_services()

        product_dicts = [p.model_dump() for p in index_req.products]
        result = index_service.index_products(product_dicts)

        return jsonify({
            "code": 0,
            "message": "success",
            "data": result
        })

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Index error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/index/products/<product_id>", methods=["PUT"])
def update_product(product_id: str):
    try:
        data = request.get_json()
        if not data:
            return jsonify({"code": 400, "message": "Request body required", "data": None}), 400

        update_req = UpdateProductRequest(**data)
        _, index_service = get_services()

        updates = {k: v for k, v in update_req.model_dump().items() if v is not None}
        success = index_service.update_product(product_id, updates)

        if success:
            return jsonify({"code": 0, "message": "success", "data": {"updated": True}})
        else:
            return jsonify({"code": 404, "message": "Product not found", "data": None}), 404

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Update error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/index/products", methods=["DELETE"])
def delete_products():
    try:
        data = request.get_json()
        if not data or "product_ids" not in data:
            return jsonify({"code": 400, "message": "Product IDs required", "data": None}), 400

        delete_req = DeleteRequest(**data)
        _, index_service = get_services()

        result = index_service.delete_products(delete_req.product_ids)

        return jsonify({
            "code": 0,
            "message": "success",
            "data": result
        })

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Delete error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/products/<product_id>", methods=["GET"])
def get_product(product_id: str):
    try:
        search_service, _ = get_services()
        product = search_service.get_product(product_id)

        if product:
            return jsonify({"code": 0, "message": "success", "data": product})
        else:
            return jsonify({"code": 404, "message": "Product not found", "data": None}), 404

    except Exception as e:
        logger.error(f"Get product error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/health", methods=["GET"])
def health():
    try:
        from app.services.milvus_service import MilvusService
        from app.services.elasticsearch_service import ElasticsearchService
        from app.services.redis_service import RedisService
        from app.config import get_config

        config = get_config()

        milvus_healthy = False
        try:
            milvus_svc = MilvusService(config.MILVUS_HOST, config.MILVUS_PORT)
            milvus_healthy = milvus_svc.collection.num_entities >= 0
        except Exception:
            pass

        es_healthy = False
        try:
            es_svc = ElasticsearchService(config.ELASTICSEARCH_HOST, int(config.ELASTICSEARCH_PORT), config.ELASTICSEARCH_INDEX, config.ES_SCHEME)
            es_healthy = es_svc.es.ping()
        except Exception:
            pass

        redis_healthy = False
        try:
            redis_svc = RedisService(config.REDIS_HOST, int(config.REDIS_PORT))
            redis_healthy = redis_svc.ping()
        except Exception:
            pass

        all_healthy = milvus_healthy and es_healthy and redis_healthy

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "status": "healthy" if all_healthy else "degraded",
                "components": {
                    "milvus": "connected" if milvus_healthy else "disconnected",
                    "elasticsearch": "connected" if es_healthy else "disconnected",
                    "redis": "connected" if redis_healthy else "disconnected"
                }
            }
        }), 200 if all_healthy else 503

    except Exception as e:
        logger.error(f"Health check error: {e}")
        return jsonify({"code": 500, "message": "Health check failed", "data": {"status": "unhealthy"}}), 500


@api_bp.route("/stats", methods=["GET"])
def stats():
    try:
        _, index_service = get_services()
        stats = index_service.get_stats()
        return jsonify({"code": 0, "message": "success", "data": stats})

    except Exception as e:
        logger.error(f"Stats error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/embed/text", methods=["POST"])
def embed_text():
    try:
        data = request.get_json()
        if not data or "texts" not in data:
            return jsonify({"code": 400, "message": "Texts list required", "data": None}), 400

        texts = data["texts"]
        if not isinstance(texts, list) or len(texts) == 0:
            return jsonify({"code": 400, "message": "texts must be a non-empty list", "data": None}), 400

        config = get_config()
        from app.services.embedding_service import EmbeddingService
        embedding_service = EmbeddingService(config.EMBEDDING_MODEL)

        embeddings = embedding_service.encode_text(texts)

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "dimension": embedding_service.get_dimension(),
                "count": len(texts),
                "embeddings": [embedding.tolist() for embedding in embeddings]
            }
        })

    except Exception as e:
        logger.error(f"Embed error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/milvus/query", methods=["GET"])
def query_milvus():
    try:
        config = get_config()
        from app.services.milvus_service import MilvusService
        milvus_service = MilvusService(config.MILVUS_HOST, config.MILVUS_PORT, config.MILVUS_COLLECTION_NAME, config.MILVUS_DIMENSION)

        collection_stats = milvus_service.get_collection_stats()

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "collection_name": collection_stats["collection_name"],
                "num_entities": collection_stats["num_entities"],
                "schema_fields": [
                    {"name": f.name, "dtype": str(f.dtype)} 
                    for f in collection_stats["schema"].fields
                ]
            }
        })

    except Exception as e:
        logger.error(f"Milvus query error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/milvus/search", methods=["POST"])
def milvus_search():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"code": 400, "message": "Request body required", "data": None}), 400

        query = data.get("query")
        if not query:
            return jsonify({"code": 400, "message": "query required", "data": None}), 400

        top_k = min(data.get("top_k", 10), 100)
        category_filter = data.get("category")

        config = get_config()
        from app.services.embedding_service import EmbeddingService
        from app.services.milvus_service import MilvusService
        from app.services.elasticsearch_service import ElasticsearchService

        embedding_service = EmbeddingService(config.EMBEDDING_MODEL)
        milvus_service = MilvusService(config.MILVUS_HOST, config.MILVUS_PORT, config.MILVUS_COLLECTION_NAME, config.MILVUS_DIMENSION)
        es_service = ElasticsearchService(config.ELASTICSEARCH_HOST, int(config.ELASTICSEARCH_PORT), config.ELASTICSEARCH_INDEX, config.ES_SCHEME)

        query_vector = embedding_service.encode_text(query)[0]

        milvus_results = milvus_service.search(
            query_vector=query_vector,
            top_k=top_k,
            category_filter=category_filter
        )

        product_ids = [hit["product_id"] for hit in milvus_results]
        products = []
        for pid in product_ids:
            product = es_service.get_product(pid)
            if product:
                hit_info = next((h for h in milvus_results if h["product_id"] == pid), {})
                product["semantic_score"] = hit_info.get("score", 0)
                products.append(product)

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "query": query,
                "total": len(products),
                "products": products
            }
        })

    except Exception as e:
        logger.error(f"Milvus search error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


# ==================== 图像搜索 API ====================

def get_image_services():
    """获取图像搜索相关服务（带缓存）"""
    global _image_services_cache

    if _image_services_cache:
        return _image_services_cache

    config = get_config()
    from app.services.image_embedding_service import ImageEmbeddingService
    from app.services.image_search_service import ImageMilvusService, ImageSearchService
    from app.services.image_index_service import ImageIndexService
    from app.services.elasticsearch_service import ElasticsearchService
    from app.services.redis_service import RedisService

    image_embedding_service = ImageEmbeddingService(config.CLIP_MODEL)
    image_milvus_service = ImageMilvusService(config.MILVUS_HOST, config.MILVUS_PORT)
    es_service = ElasticsearchService(
        config.ELASTICSEARCH_HOST, int(config.ELASTICSEARCH_PORT),
        config.ELASTICSEARCH_INDEX, config.ES_SCHEME
    )
    redis_service = RedisService(
        config.REDIS_HOST, int(config.REDIS_PORT),
        int(config.REDIS_DB), config.SEARCH_CACHE_TTL
    )

    image_search_service = ImageSearchService(
        image_embedding_service, image_milvus_service,
        es_service, redis_service, config
    )
    image_index_service = ImageIndexService(
        image_embedding_service, image_milvus_service, es_service
    )

    _image_services_cache = {
        "image_search_service": image_search_service,
        "image_index_service": image_index_service,
        "image_embedding_service": image_embedding_service,
        "image_milvus_service": image_milvus_service
    }

    return _image_services_cache


@api_bp.route("/search/image", methods=["POST"])
def search_by_image():
    """
    图像搜索接口 - 上传图片搜索相似商品
    
    Request:
        {
            "image": "base64编码的图片",
            "limit": 20,
            "offset": 0,
            "filters": {"category": "sofa", "price_range": {"min": 0, "max": 5000}}
        }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"code": 400, "message": "Request body required", "data": None}), 400

        search_req = ImageSearchRequest(**data)
        services = get_image_services()
        image_search_service = services["image_search_service"]

        result = image_search_service.search_by_image(
            image=search_req.image,
            limit=search_req.limit,
            offset=search_req.offset,
            filters=search_req.filters or {}
        )

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "total": result.get("total", 0),
                "products": result.get("products", []),
                "processing_time_ms": result.get("processing_time_ms", 0),
                "search_type": "image"
            }
        })

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Image search error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/search/text-to-image", methods=["POST"])
def search_text_to_image():
    """
    跨模态搜索接口 - 用文字搜索视觉相似的商品
    
    Request:
        {
            "query": "红色皮质沙发",
            "limit": 20,
            "offset": 0,
            "filters": {}
        }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"code": 400, "message": "Request body required", "data": None}), 400

        search_req = TextToImageSearchRequest(**data)
        services = get_image_services()
        image_search_service = services["image_search_service"]

        result = image_search_service.search_by_text_clip(
            query=search_req.query,
            limit=search_req.limit,
            offset=search_req.offset,
            filters=search_req.filters or {}
        )

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "total": result.get("total", 0),
                "products": result.get("products", []),
                "processing_time_ms": result.get("processing_time_ms", 0),
                "search_type": "text_to_image"
            }
        })

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Text-to-image search error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/index/images", methods=["POST"])
def index_product_images():
    """
    图像索引接口 - 批量索引商品图片
    
    Request:
        {
            "products": [
                {
                    "product_id": "SKU123",
                    "image_url": "https://example.com/image.jpg",
                    "category": "sofa"
                }
            ]
        }
    """
    try:
        data = request.get_json()
        if not data or "products" not in data:
            return jsonify({"code": 400, "message": "Products list required", "data": None}), 400

        index_req = ImageIndexRequest(**data)
        services = get_image_services()
        image_index_service = services["image_index_service"]

        product_dicts = [p.model_dump() for p in index_req.products]
        result = image_index_service.index_product_images(product_dicts)

        return jsonify({
            "code": 0,
            "message": "success",
            "data": result
        })

    except ValueError as e:
        return jsonify({"code": 400, "message": str(e), "data": None}), 400
    except Exception as e:
        logger.error(f"Image index error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/index/images/<product_id>", methods=["PUT"])
def update_product_image(product_id: str):
    """更新单个商品图片"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"code": 400, "message": "Request body required", "data": None}), 400

        image_data = data.get("image_data") or data.get("image_url")
        if not image_data:
            return jsonify({"code": 400, "message": "image_data or image_url required", "data": None}), 400

        services = get_image_services()
        image_index_service = services["image_index_service"]

        success = image_index_service.update_product_image(
            product_id=product_id,
            image=data.get("image_data") or data.get("image_url"),
            category=data.get("category", ""),
            image_url=data.get("image_url", "")
        )

        if success:
            return jsonify({"code": 0, "message": "success", "data": {"updated": True}})
        else:
            return jsonify({"code": 500, "message": "Failed to update image", "data": None}), 500

    except Exception as e:
        logger.error(f"Update image error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/index/images", methods=["DELETE"])
def delete_product_images():
    """批量删除商品图片向量"""
    try:
        data = request.get_json()
        if not data or "product_ids" not in data:
            return jsonify({"code": 400, "message": "Product IDs required", "data": None}), 400

        product_ids = data["product_ids"]
        if not isinstance(product_ids, list) or len(product_ids) == 0:
            return jsonify({"code": 400, "message": "product_ids must be a non-empty list", "data": None}), 400

        services = get_image_services()
        image_index_service = services["image_index_service"]

        result = image_index_service.delete_product_images(product_ids)

        return jsonify({
            "code": 0,
            "message": "success",
            "data": result
        })

    except Exception as e:
        logger.error(f"Delete images error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/embed/image", methods=["POST"])
def embed_image():
    """
    图像向量化接口（调试用）
    
    Request:
        {
            "image": "base64编码的图片"
        }
    """
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"code": 400, "message": "image required", "data": None}), 400

        services = get_image_services()
        image_embedding_service = services["image_embedding_service"]

        embedding = image_embedding_service.encode_image(data["image"])

        return jsonify({
            "code": 0,
            "message": "success",
            "data": {
                "dimension": image_embedding_service.get_dimension(),
                "embedding": embedding.tolist()
            }
        })

    except Exception as e:
        logger.error(f"Image embed error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500


@api_bp.route("/image/stats", methods=["GET"])
def image_stats():
    """获取图像索引统计"""
    try:
        services = get_image_services()
        image_index_service = services["image_index_service"]
        stats = image_index_service.get_stats()

        return jsonify({
            "code": 0,
            "message": "success",
            "data": stats
        })

    except Exception as e:
        logger.error(f"Image stats error: {e}")
        return jsonify({"code": 500, "message": "Internal server error", "data": None}), 500
