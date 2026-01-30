import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestEmbeddingService:
    def test_encode_single_text(self):
        from app.services.embedding_service import EmbeddingService
        service = EmbeddingService("all-MiniLM-L6-v2")
        result = service.encode_text("test query")
        assert result.shape == (1, 384)
        assert result.dtype == float

    def test_encode_multiple_texts(self):
        from app.services.embedding_service import EmbeddingService
        service = EmbeddingService("all-MiniLM-L6-v2")
        texts = ["test query 1", "test query 2", "test query 3"]
        result = service.encode_text(texts)
        assert result.shape == (3, 384)

    def test_encode_product(self):
        from app.services.embedding_service import EmbeddingService
        service = EmbeddingService("all-MiniLM-L6-v2")
        result = service.encode_product(
            name="北欧风格小户型沙发",
            description="三人座布艺沙发，适合小空间",
            tags=["北欧风", "小户型", "布艺"]
        )
        assert result.shape == (384,)

    def test_get_dimension(self):
        from app.services.embedding_service import EmbeddingService
        service = EmbeddingService("all-MiniLM-L6-v2")
        assert service.get_dimension() == 384


class TestSearchRequestValidation:
    def test_valid_search_request(self):
        from app.api.validators import SearchRequest
        req = SearchRequest(query="适合小户型的沙发", limit=10, offset=0)
        assert req.query == "适合小户型的沙发"
        assert req.limit == 10

    def test_search_request_with_filters(self):
        from app.api.validators import SearchRequest
        req = SearchRequest(
            query="沙发",
            limit=20,
            filters={"category": "sofa", "price_range": {"min": 1000, "max": 5000}}
        )
        assert req.filters["category"] == "sofa"

    def test_invalid_search_request_empty_query(self):
        from app.api.validators import SearchRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            SearchRequest(query="")

    def test_search_request_invalid_limit(self):
        from app.api.validators import SearchRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            SearchRequest(query="test", limit=200)


class TestProductModel:
    def test_valid_product(self):
        from app.api.validators import ProductModel
        product = ProductModel(
            product_id="SKU123",
            name="测试商品",
            description="商品描述",
            price=99.99
        )
        assert product.product_id == "SKU123"
        assert product.price == 99.99

    def test_product_with_tags(self):
        from app.api.validators import ProductModel
        product = ProductModel(
            product_id="SKU456",
            name="测试商品",
            tags=["tag1", "tag2", "tag3"]
        )
        assert len(product.tags) == 3


class TestIndexRequest:
    def test_valid_index_request(self):
        from app.api.validators import IndexRequest, ProductModel
        req = IndexRequest(
            products=[
                ProductModel(product_id="SKU001", name="商品1", price=100),
                ProductModel(product_id="SKU002", name="商品2", price=200),
            ]
        )
        assert len(req.products) == 2

    def test_empty_products(self):
        from app.api.validators import IndexRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            IndexRequest(products=[])


class TestDeleteRequest:
    def test_valid_delete_request(self):
        from app.api.validators import DeleteRequest
        req = DeleteRequest(product_ids=["SKU001", "SKU002"])
        assert len(req.product_ids) == 2

    def test_empty_product_ids(self):
        from app.api.validators import DeleteRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            DeleteRequest(product_ids=[])


class TestFlaskApp:
    def test_app_creation(self):
        from app import create_app
        app = create_app()
        assert app is not None
        assert app.config["TESTING"] is False

    def test_app_index_route(self):
        from app import create_app
        app = create_app()
        client = app.test_client()
        response = client.get("/")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "ok"
