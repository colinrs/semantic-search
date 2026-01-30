from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union, Optional
import logging

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.dimension}")

    def encode_text(self, text: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        embeddings = self.model.encode(text, normalize_embeddings=normalize)
        return embeddings

    def encode_product(self, name: str, description: str, tags: List[str] = None) -> np.ndarray:
        text_content = self._build_product_text(name, description, tags)
        return self.encode_text(text_content)[0]

    def batch_encode_products(
        self, products: List[dict], name_field: str = "name",
        description_field: str = "description", tags_field: str = "tags"
    ) -> np.ndarray:
        texts = []
        for product in products:
            name = product.get(name_field, "")
            description = product.get(description_field, "")
            tags = product.get(tags_field, [])
            texts.append(self._build_product_text(name, description, tags))
        return self.encode_text(texts)

    def _build_product_text(self, name: str, description: str, tags: List[str] = None) -> str:
        parts = [name, description]
        if tags:
            parts.append(" ".join(tags))
        return " ".join(parts)

    def get_dimension(self) -> int:
        return self.dimension
