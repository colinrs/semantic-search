from app.services.image_embedding_service import ImageEmbeddingService
from app.services.image_search_service import ImageMilvusService
from app.services.elasticsearch_service import ElasticsearchService
from PIL import Image
import numpy as np
from typing import List, Dict, Any, Union
import requests
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


class ImageIndexService:
    """图像索引服务 - 负责商品图片的向量化和索引"""

    def __init__(
        self,
        image_embedding_service: ImageEmbeddingService,
        image_milvus_service: ImageMilvusService,
        es_service: ElasticsearchService
    ):
        self.image_embedding_service = image_embedding_service
        self.image_milvus_service = image_milvus_service
        self.es_service = es_service

    def index_product_images(self, products: List[Dict[str, Any]]) -> Dict[str, int]:
        """
        索引商品图片
        
        Args:
            products: 商品列表，每个商品需包含 product_id 和 image_url 或 image_data
        
        Returns:
            索引结果统计
        """
        if not products:
            return {"indexed": 0, "failed": 0, "skipped": 0}

        logger.info(f"开始索引 {len(products)} 个商品图片")

        indexed = 0
        failed = 0
        skipped = 0
        milvus_entities = []

        for product in products:
            product_id = product.get("product_id")
            image_url = product.get("image_url")
            image_data = product.get("image_data")  # base64 或 bytes

            if not product_id:
                skipped += 1
                continue

            try:
                # 获取图片
                if image_data:
                    image = image_data
                elif image_url:
                    image = self._download_image(image_url)
                    if image is None:
                        logger.warning(f"Failed to download image for {product_id}: {image_url}")
                        failed += 1
                        continue
                else:
                    skipped += 1
                    continue

                # 生成图像向量
                embedding = self.image_embedding_service.encode_image(image)
                embedding = np.array(embedding, dtype=np.float32)

                milvus_entities.append({
                    "product_id": product_id,
                    "image_embedding": embedding,
                    "category": product.get("category", ""),
                    "image_url": image_url or ""
                })
                indexed += 1

            except Exception as e:
                logger.error(f"Failed to process image for {product_id}: {e}")
                failed += 1

        # 批量写入 Milvus
        if milvus_entities:
            self.image_milvus_service.insert_images(milvus_entities)
            self.image_milvus_service.flush()

        logger.info(f"图片索引完成: indexed={indexed}, failed={failed}, skipped={skipped}")
        return {"indexed": indexed, "failed": failed, "skipped": skipped}

    def index_single_product_image(
        self,
        product_id: str,
        image: Union[Image.Image, bytes, str],
        category: str = "",
        image_url: str = ""
    ) -> bool:
        """索引单个商品图片"""
        try:
            embedding = self.image_embedding_service.encode_image(image)
            embedding = np.array(embedding, dtype=np.float32)

            self.image_milvus_service.insert_images([{
                "product_id": product_id,
                "image_embedding": embedding,
                "category": category,
                "image_url": image_url
            }])
            self.image_milvus_service.flush()

            logger.info(f"Indexed image for product {product_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to index image for {product_id}: {e}")
            return False

    def delete_product_images(self, product_ids: List[str]) -> Dict[str, int]:
        """删除商品图片向量"""
        if not product_ids:
            return {"deleted": 0}

        self.image_milvus_service.delete_by_product_ids(product_ids)
        logger.info(f"Deleted {len(product_ids)} product images")
        return {"deleted": len(product_ids)}

    def update_product_image(
        self,
        product_id: str,
        image: Union[Image.Image, bytes, str],
        category: str = "",
        image_url: str = ""
    ) -> bool:
        """更新商品图片向量（先删后插）"""
        try:
            # 删除旧向量
            self.image_milvus_service.delete_by_product_ids([product_id])

            # 插入新向量
            return self.index_single_product_image(product_id, image, category, image_url)

        except Exception as e:
            logger.error(f"Failed to update image for {product_id}: {e}")
            return False

    def _download_image(self, url: str, timeout: int = 10) -> bytes:
        """下载图片"""
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.content
        except Exception as e:
            logger.error(f"Failed to download image from {url}: {e}")
            return None

    def get_stats(self) -> Dict[str, Any]:
        """获取图像索引统计"""
        return self.image_milvus_service.get_collection_stats()
