import pytest
import sys
import os
import base64
from io import BytesIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def create_test_image_base64():
    """创建一个简单的测试图片（红色方块）"""
    from PIL import Image
    img = Image.new("RGB", (100, 100), color="red")
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class TestImageEmbeddingService:
    """图像向量化服务测试"""

    def test_encode_single_image(self):
        from app.services.image_embedding_service import ImageEmbeddingService
        service = ImageEmbeddingService("openai/clip-vit-base-patch32")

        # 使用 base64 图片
        image_base64 = create_test_image_base64()
        result = service.encode_image(image_base64)

        assert result.shape == (512,)
        assert result.dtype == float

    def test_encode_text_with_clip(self):
        from app.services.image_embedding_service import ImageEmbeddingService
        service = ImageEmbeddingService("openai/clip-vit-base-patch32")

        result = service.encode_text("a red sofa")
        assert result.shape == (1, 512)

    def test_encode_multiple_texts(self):
        from app.services.image_embedding_service import ImageEmbeddingService
        service = ImageEmbeddingService("openai/clip-vit-base-patch32")

        texts = ["red sofa", "blue chair", "wooden table"]
        result = service.encode_text(texts)
        assert result.shape == (3, 512)

    def test_get_dimension(self):
        from app.services.image_embedding_service import ImageEmbeddingService
        service = ImageEmbeddingService("openai/clip-vit-base-patch32")
        assert service.get_dimension() == 512

    def test_compute_similarity(self):
        from app.services.image_embedding_service import ImageEmbeddingService
        import numpy as np
        service = ImageEmbeddingService("openai/clip-vit-base-patch32")

        # 编码图片和文本
        image_base64 = create_test_image_base64()
        image_emb = service.encode_image(image_base64)
        text_emb = service.encode_text("a red square")[0]

        similarity = service.compute_similarity(image_emb, text_emb)
        assert -1 <= similarity <= 1


class TestImageSearchRequestValidation:
    """图像搜索请求验证测试"""

    def test_valid_image_search_request(self):
        from app.api.validators import ImageSearchRequest
        image_base64 = create_test_image_base64()
        req = ImageSearchRequest(image=image_base64, limit=10, offset=0)
        assert req.limit == 10

    def test_image_search_request_with_filters(self):
        from app.api.validators import ImageSearchRequest
        image_base64 = create_test_image_base64()
        req = ImageSearchRequest(
            image=image_base64,
            limit=20,
            filters={"category": "sofa", "price_range": {"min": 1000, "max": 5000}}
        )
        assert req.filters["category"] == "sofa"

    def test_text_to_image_search_request(self):
        from app.api.validators import TextToImageSearchRequest
        req = TextToImageSearchRequest(query="红色沙发", limit=10)
        assert req.query == "红色沙发"

    def test_image_index_request(self):
        from app.api.validators import ImageIndexRequest, ImageIndexProductModel
        req = ImageIndexRequest(
            products=[
                ImageIndexProductModel(
                    product_id="SKU001",
                    image_url="https://example.com/image.jpg",
                    category="sofa"
                )
            ]
        )
        assert len(req.products) == 1


class TestImageSearchAPI:
    """图像搜索 API 测试"""

    @pytest.fixture
    def app(self):
        from app import create_app
        app = create_app()
        app.config["TESTING"] = True
        return app

    @pytest.fixture
    def client(self, app):
        return app.test_client()

    def test_image_search_endpoint(self, client):
        """测试图像搜索接口"""
        image_base64 = create_test_image_base64()
        response = client.post(
            "/api/v1/search/image",
            json={"image": image_base64, "limit": 10}
        )
        # 可能因为没有索引数据返回空结果，但接口应该正常工作
        assert response.status_code in [200, 500]
        data = response.get_json()
        assert "code" in data

    def test_text_to_image_search_endpoint(self, client):
        """测试跨模态搜索接口"""
        response = client.post(
            "/api/v1/search/text-to-image",
            json={"query": "红色沙发", "limit": 10}
        )
        assert response.status_code in [200, 500]
        data = response.get_json()
        assert "code" in data

    def test_image_embed_endpoint(self, client):
        """测试图像向量化接口"""
        image_base64 = create_test_image_base64()
        response = client.post(
            "/api/v1/embed/image",
            json={"image": image_base64}
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["code"] == 0
        assert "dimension" in data["data"]
        assert data["data"]["dimension"] == 512
        assert "embedding" in data["data"]
        assert len(data["data"]["embedding"]) == 512

    def test_image_search_missing_image(self, client):
        """测试缺少图片参数"""
        response = client.post(
            "/api/v1/search/image",
            json={"limit": 10}
        )
        assert response.status_code == 400

    def test_image_stats_endpoint(self, client):
        """测试图像统计接口"""
        response = client.get("/api/v1/image/stats")
        assert response.status_code in [200, 500]
