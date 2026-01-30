from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="搜索查询")
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    filters: Optional[Dict[str, Any]] = None


class ProductModel(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=255)
    description: str = Field(default="", max_length=2000)
    category: str = Field(default="", max_length=64)
    price: float = Field(default=0.0, ge=0)
    stock: int = Field(default=0, ge=0)
    margin: float = Field(default=0.0, ge=0)
    is_new: bool = False
    popularity: int = Field(default=0, ge=0)
    tags: List[str] = Field(default_factory=list)
    image_url: Optional[str] = None


class IndexRequest(BaseModel):
    products: List[ProductModel]


class UpdateProductRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=2000)
    category: Optional[str] = Field(None, max_length=64)
    price: Optional[float] = Field(None, ge=0)
    stock: Optional[int] = Field(None, ge=0)
    margin: Optional[float] = Field(None, ge=0)
    is_new: Optional[bool] = None
    popularity: Optional[int] = Field(None, ge=0)
    tags: Optional[List[str]] = None


class DeleteRequest(BaseModel):
    product_ids: List[str] = Field(..., min_length=1)


class SearchFilters(BaseModel):
    category: Optional[str] = None
    price_range: Optional[Dict[str, float]] = None
    in_stock: Optional[bool] = None


class ImageSearchRequest(BaseModel):
    """图像搜索请求"""
    image: str = Field(..., description="Base64 编码的图片数据")
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    filters: Optional[Dict[str, Any]] = None


class TextToImageSearchRequest(BaseModel):
    """文本到图像的跨模态搜索请求"""
    query: str = Field(..., min_length=1, max_length=500, description="搜索文本")
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    filters: Optional[Dict[str, Any]] = None


class ImageIndexProductModel(BaseModel):
    """图像索引商品模型"""
    product_id: str = Field(..., min_length=1, max_length=64)
    image_url: Optional[str] = Field(None, max_length=1024)
    image_data: Optional[str] = Field(None, description="Base64 编码的图片数据")
    category: str = Field(default="", max_length=64)


class ImageIndexRequest(BaseModel):
    """图像索引请求"""
    products: List[ImageIndexProductModel] = Field(..., min_length=1)
