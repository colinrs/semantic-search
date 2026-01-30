import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import numpy as np
from typing import List, Union, Optional
from io import BytesIO
import base64
import logging

logger = logging.getLogger(__name__)


class ImageEmbeddingService:
    """图像向量化服务，使用 CLIP 模型"""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        logger.info(f"Loading CLIP model: {model_name}")
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.dimension = self.model.config.projection_dim  # 512 for clip-vit-base-patch32
        logger.info(f"CLIP model loaded, dimension: {self.dimension}, device: {self.device}")

    def encode_image(self, image: Union[Image.Image, bytes, str]) -> np.ndarray:
        """
        将单张图片编码为向量
        
        Args:
            image: PIL Image, bytes, 或 base64 字符串
        
        Returns:
            归一化的图像向量 (512维)
        """
        pil_image = self._to_pil_image(image)
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            # 归一化
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

        return image_features.cpu().numpy()[0]

    def encode_images(self, images: List[Union[Image.Image, bytes, str]]) -> np.ndarray:
        """批量编码图片"""
        pil_images = [self._to_pil_image(img) for img in images]
        inputs = self.processor(images=pil_images, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

        return image_features.cpu().numpy()

    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        使用 CLIP 编码文本（用于跨模态搜索）
        
        Args:
            text: 单个文本或文本列表
        
        Returns:
            归一化的文本向量 (512维)
        """
        if isinstance(text, str):
            text = [text]

        inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True).to(self.device)

        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        return text_features.cpu().numpy()

    def _to_pil_image(self, image: Union[Image.Image, bytes, str]) -> Image.Image:
        """将各种格式转换为 PIL Image"""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        elif isinstance(image, bytes):
            return Image.open(BytesIO(image)).convert("RGB")
        elif isinstance(image, str):
            # base64 字符串
            if image.startswith("data:image"):
                # 移除 data:image/xxx;base64, 前缀
                image = image.split(",")[1]
            image_bytes = base64.b64decode(image)
            return Image.open(BytesIO(image_bytes)).convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

    def get_dimension(self) -> int:
        return self.dimension

    def compute_similarity(self, image_embedding: np.ndarray, text_embedding: np.ndarray) -> float:
        """计算图像和文本向量的余弦相似度"""
        return float(np.dot(image_embedding, text_embedding))
