import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app


@pytest.fixture
def app():
    app = create_app()
    app.config["TESTING"] = True
    return app


@pytest.fixture
def client(app):
    return app.test_client()


class TestHealthEndpoint:
    def test_health_check(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code in [200, 503]
        data = response.get_json()
        assert "code" in data
        assert "data" in data
        assert "components" in data.get("data", {})


class TestSearchEndpoint:
    def test_search_valid_request(self, client):
        response = client.post(
            "/api/v1/search",
            json={"query": "适合小户型的沙发", "limit": 10}
        )
        data = response.get_json()
        assert "code" in data
        assert "data" in data

    def test_search_empty_request(self, client):
        response = client.post("/api/v1/search", json={})
        assert response.status_code == 400

    def test_search_missing_query(self, client):
        response = client.post("/api/v1/search", json={"limit": 10})
        assert response.status_code == 400

    def test_search_with_filters(self, client):
        response = client.post(
            "/api/v1/search",
            json={
                "query": "沙发",
                "limit": 10,
                "filters": {"category": "sofa", "price_range": {"min": 1000, "max": 5000}}
            }
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0


class TestIndexEndpoint:
    def test_index_products_valid(self, client):
        response = client.post(
            "/api/v1/index/products",
            json={
                "products": [
                    {
                        "product_id": "TEST-SKU-001",
                        "name": "测试商品",
                        "description": "测试描述",
                        "price": 99.99,
                        "category": "test"
                    }
                ]
            }
        )
        data = response.get_json()
        assert "code" in data

    def test_index_products_empty(self, client):
        response = client.post("/api/v1/index/products", json={"products": []})
        assert response.status_code == 400

    def test_index_products_missing_products(self, client):
        response = client.post("/api/v1/index/products", json={})
        assert response.status_code == 400


class TestDeleteEndpoint:
    def test_delete_products_valid(self, client):
        response = client.request(
            "DELETE",
            "/api/v1/index/products",
            json={"product_ids": ["TEST-SKU-001"]}
        )
        data = response.get_json()
        assert "code" in data

    def test_delete_products_empty_list(self, client):
        response = client.request(
            "DELETE",
            "/api/v1/index/products",
            json={"product_ids": []}
        )
        assert response.status_code == 400


class TestStatsEndpoint:
    def test_stats_endpoint(self, client):
        response = client.get("/api/v1/stats")
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0
        assert "data" in data


class TestEmbedEndpoint:
    def test_embed_single_text(self, client):
        response = client.post(
            "/api/v1/embed/text",
            json={"texts": ["适合小户型的沙发"]}
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0
        assert "dimension" in data["data"]
        assert "embeddings" in data["data"]
        assert len(data["data"]["embeddings"]) == 1

    def test_embed_multiple_texts(self, client):
        response = client.post(
            "/api/v1/embed/text",
            json={"texts": ["沙发", "床", "餐桌"]}
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0
        assert len(data["data"]["embeddings"]) == 3

    def test_embed_empty_list(self, client):
        response = client.post(
            "/api/v1/embed/text",
            json={"texts": []}
        )
        assert response.status_code == 400

    def test_embed_missing_texts(self, client):
        response = client.post(
            "/api/v1/embed/text",
            json={}
        )
        assert response.status_code == 400


class TestMilvusEndpoints:
    def test_milvus_query(self, client):
        response = client.get("/api/v1/milvus/query")
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0
        assert "collection_name" in data["data"]
        assert "num_entities" in data["data"]
        assert "schema_fields" in data["data"]

    def test_milvus_search_valid(self, client):
        response = client.post(
            "/api/v1/milvus/search",
            json={"query": "沙发", "top_k": 5}
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0
        assert "query" in data["data"]
        assert "total" in data["data"]
        assert "products" in data["data"]

    def test_milvus_search_with_category(self, client):
        response = client.post(
            "/api/v1/milvus/search",
            json={"query": "家具", "category": "sofa", "top_k": 10}
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0

    def test_milvus_search_missing_query(self, client):
        response = client.post(
            "/api/v1/milvus/search",
            json={}
        )
        assert response.status_code == 400
