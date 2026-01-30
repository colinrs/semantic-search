from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class Product:
    def __init__(
        self,
        product_id: str,
        name: str,
        description: str = "",
        category: str = "",
        price: float = 0.0,
        stock: int = 0,
        margin: float = 0.0,
        is_new: bool = False,
        popularity: int = 0,
        tags: List[str] = None,
        image_url: str = None,
        created_at: datetime = None,
        updated_at: datetime = None
    ):
        self.product_id = product_id
        self.name = name
        self.description = description
        self.category = category
        self.price = price
        self.stock = stock
        self.margin = margin
        self.is_new = is_new
        self.popularity = popularity
        self.tags = tags or []
        self.image_url = image_url
        self.created_at = created_at or datetime.now()
        self.updated_at = updated_at or datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "product_id": self.product_id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "price": self.price,
            "stock": self.stock,
            "margin": self.margin,
            "is_new": self.is_new,
            "popularity": self.popularity,
            "tags": self.tags,
            "image_url": self.image_url,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Product":
        created_at = data.get("created_at")
        updated_at = data.get("updated_at")
        if isinstance(created_at, str):
            from datetime import datetime
            created_at = datetime.fromisoformat(created_at)
        if isinstance(updated_at, str):
            from datetime import datetime
            updated_at = datetime.fromisoformat(updated_at)

        return cls(
            product_id=data["product_id"],
            name=data["name"],
            description=data.get("description", ""),
            category=data.get("category", ""),
            price=data.get("price", 0.0),
            stock=data.get("stock", 0),
            margin=data.get("margin", 0.0),
            is_new=data.get("is_new", False),
            popularity=data.get("popularity", 0),
            tags=data.get("tags", []),
            image_url=data.get("image_url"),
            created_at=created_at,
            updated_at=updated_at,
        )
