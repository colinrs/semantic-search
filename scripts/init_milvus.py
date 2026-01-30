#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milvus Collection 初始化和管理脚本

功能：
1. 创建文本向量 Collection (product_embeddings)
2. 创建图像向量 Collection (product_image_embeddings)
3. 管理索引和 Collection

使用方法：
    python scripts/init_milvus.py              # 初始化所有 Collection
    python scripts/init_milvus.py --recreate   # 删除并重建
    python scripts/init_milvus.py --stats      # 查看统计信息
    python scripts/init_milvus.py --drop       # 删除所有 Collection
"""

import argparse
from pymilvus import connections, Collection, utility, FieldSchema, CollectionSchema, DataType
import sys

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"

# 文本向量 Collection
TEXT_COLLECTION_NAME = "product_embeddings"
TEXT_DIMENSION = 384

# 图像向量 Collection
IMAGE_COLLECTION_NAME = "product_image_embeddings"
IMAGE_DIMENSION = 512


def connect_milvus():
    try:
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
        print(f"✓ Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")
        return True
    except Exception as e:
        print(f"✗ Failed to connect to Milvus: {e}")
        return False


def create_text_collection():
    """创建文本向量 Collection"""
    if utility.has_collection(TEXT_COLLECTION_NAME):
        print(f"  Collection {TEXT_COLLECTION_NAME} already exists")
        collection = Collection(name=TEXT_COLLECTION_NAME)
    else:
        print(f"  Creating collection {TEXT_COLLECTION_NAME}")
        fields = [
            FieldSchema(name="product_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=TEXT_DIMENSION),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=4096),
        ]
        schema = CollectionSchema(fields=fields, description="Product text embeddings for semantic search")
        collection = Collection(name=TEXT_COLLECTION_NAME, schema=schema)

        print(f"  Creating index for field 'embedding'")
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        collection.create_index(field_name="embedding", index_params=index_params)

    print(f"  Loading collection {TEXT_COLLECTION_NAME}")
    collection.load()
    return collection


def create_image_collection():
    """创建图像向量 Collection"""
    if utility.has_collection(IMAGE_COLLECTION_NAME):
        print(f"  Collection {IMAGE_COLLECTION_NAME} already exists")
        collection = Collection(name=IMAGE_COLLECTION_NAME)
    else:
        print(f"  Creating collection {IMAGE_COLLECTION_NAME}")
        fields = [
            FieldSchema(name="product_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="image_embedding", dtype=DataType.FLOAT_VECTOR, dim=IMAGE_DIMENSION),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="image_url", dtype=DataType.VARCHAR, max_length=1024),
        ]
        schema = CollectionSchema(fields=fields, description="Product image embeddings for visual search")
        collection = Collection(name=IMAGE_COLLECTION_NAME, schema=schema)

        print(f"  Creating index for field 'image_embedding'")
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        collection.create_index(field_name="image_embedding", index_params=index_params)

    print(f"  Loading collection {IMAGE_COLLECTION_NAME}")
    collection.load()
    return collection


def create_all_collections():
    """创建所有 Collection"""
    print("\n[1/2] 创建文本向量 Collection...")
    create_text_collection()
    
    print("\n[2/2] 创建图像向量 Collection...")
    create_image_collection()
    
    print("\n✓ 所有 Collection 初始化完成!")


def drop_collection(name: str):
    if utility.has_collection(name):
        utility.drop_collection(name)
        print(f"  Dropped collection {name}")
    else:
        print(f"  Collection {name} does not exist")


def drop_all_collections():
    """删除所有 Collection"""
    print("\n删除所有 Collection...")
    drop_collection(TEXT_COLLECTION_NAME)
    drop_collection(IMAGE_COLLECTION_NAME)
    print("✓ 所有 Collection 已删除")


def get_stats():
    """显示所有 Collection 统计信息"""
    print("\n" + "=" * 50)
    print("Milvus Collection 统计信息")
    print("=" * 50)
    
    collections = [TEXT_COLLECTION_NAME, IMAGE_COLLECTION_NAME]
    
    for name in collections:
        print(f"\n[{name}]")
        if utility.has_collection(name):
            collection = Collection(name=name)
            print(f"  状态: 存在")
            print(f"  向量数: {collection.num_entities}")
            print(f"  字段: {[f.name for f in collection.schema.fields]}")
        else:
            print(f"  状态: 不存在")
    
    print("\n" + "=" * 50)


def main():
    parser = argparse.ArgumentParser(description="Milvus Collection 初始化和管理脚本")
    parser.add_argument("--recreate", action="store_true", help="删除并重建所有 Collection")
    parser.add_argument("--drop", action="store_true", help="删除所有 Collection")
    parser.add_argument("--stats", action="store_true", help="显示 Collection 统计信息")
    parser.add_argument("--text-only", action="store_true", help="仅操作文本向量 Collection")
    parser.add_argument("--image-only", action="store_true", help="仅操作图像向量 Collection")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("Milvus Collection 管理工具")
    print("=" * 50)

    if not connect_milvus():
        sys.exit(1)

    if args.drop:
        if args.text_only:
            drop_collection(TEXT_COLLECTION_NAME)
        elif args.image_only:
            drop_collection(IMAGE_COLLECTION_NAME)
        else:
            drop_all_collections()
    elif args.recreate:
        if args.text_only:
            drop_collection(TEXT_COLLECTION_NAME)
            create_text_collection()
        elif args.image_only:
            drop_collection(IMAGE_COLLECTION_NAME)
            create_image_collection()
        else:
            drop_all_collections()
            if connect_milvus():
                create_all_collections()
    elif args.stats:
        get_stats()
    else:
        create_all_collections()

    connections.disconnect(alias="default")
    print("\nDone!")


if __name__ == "__main__":
    main()
