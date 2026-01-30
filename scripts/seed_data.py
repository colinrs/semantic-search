#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义搜索系统 - 示例数据导入脚本

功能：
1. 生成家具类商品示例数据
2. 写入 Elasticsearch（商品详情）
3. 写入 Milvus（文本向量）
4. 可选：写入图像向量（需要图片 URL）

使用方法：
    python scripts/seed_data.py              # 导入默认示例数据
    python scripts/seed_data.py --count 100  # 导入 100 条数据
    python scripts/seed_data.py --clear      # 清空后重新导入
"""

import sys
import os
import argparse
import random
import logging
from typing import List, Dict, Any

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==================== 示例数据定义 ====================

CATEGORIES = {
    "sofa": {
        "names": [
            "北欧风格三人沙发", "现代简约布艺沙发", "轻奢真皮沙发", "小户型双人沙发",
            "转角L型沙发", "懒人单人沙发", "复古美式沙发", "日式原木沙发",
            "意式极简沙发", "科技布沙发", "猫抓布沙发", "模块组合沙发"
        ],
        "descriptions": [
            "采用高密度海绵填充，久坐不塌陷，舒适度极佳",
            "优质实木框架，稳固耐用，承重力强",
            "可拆洗设计，方便清洁打理",
            "人体工学设计，完美贴合腰背曲线",
            "简约线条设计，百搭各种家居风格",
            "环保面料，亲肤透气，四季皆宜"
        ],
        "tags": ["沙发", "客厅", "布艺", "真皮", "北欧", "现代", "小户型", "舒适"]
    },
    "bed": {
        "names": [
            "北欧实木双人床", "现代简约软包床", "轻奢真皮床", "日式榻榻米床",
            "美式复古床", "儿童上下床", "智能电动床", "悬浮床架",
            "储物床", "皮艺床", "布艺床", "原木床"
        ],
        "descriptions": [
            "优质橡木材质，纹理清晰自然",
            "软包床头设计，靠背舒适",
            "静音排骨架，翻身无声",
            "大容量储物空间，收纳更方便",
            "环保水性漆，安全无异味",
            "加厚床板，承重更强"
        ],
        "tags": ["床", "卧室", "实木", "软包", "储物", "双人床", "北欧", "现代"]
    },
    "table": {
        "names": [
            "北欧实木餐桌", "岩板餐桌", "可伸缩餐桌", "圆形餐桌",
            "玻璃餐桌", "大理石餐桌", "折叠餐桌", "吧台桌",
            "茶几", "边几", "书桌", "电脑桌"
        ],
        "descriptions": [
            "天然岩板台面，耐高温耐刮花",
            "可伸缩设计，灵活适应不同场景",
            "圆角处理，安全防撞",
            "稳固金属桌腿，承重力强",
            "简约设计，易于清洁",
            "多功能设计，一桌多用"
        ],
        "tags": ["餐桌", "茶几", "书桌", "实木", "岩板", "北欧", "现代", "餐厅"]
    },
    "chair": {
        "names": [
            "人体工学办公椅", "北欧餐椅", "休闲躺椅", "电竞椅",
            "折叠椅", "吧台椅", "摇椅", "懒人沙发椅",
            "梳妆椅", "阅读椅", "老板椅", "会议椅"
        ],
        "descriptions": [
            "人体工学设计，久坐不累",
            "透气网布材质，夏天也舒适",
            "多档位调节，满足不同需求",
            "静音滚轮，移动顺畅",
            "加厚坐垫，舒适柔软",
            "简约造型，百搭各种风格"
        ],
        "tags": ["椅子", "办公椅", "餐椅", "人体工学", "舒适", "北欧", "现代"]
    },
    "cabinet": {
        "names": [
            "北欧电视柜", "现代鞋柜", "衣柜", "书柜",
            "餐边柜", "床头柜", "斗柜", "玄关柜",
            "酒柜", "展示柜", "储物柜", "阳台柜"
        ],
        "descriptions": [
            "大容量设计，收纳更多物品",
            "分区合理，分类存放",
            "静音滑轨，开合顺畅",
            "环保板材，健康无忧",
            "简约设计，美观实用",
            "防潮防虫，经久耐用"
        ],
        "tags": ["柜子", "收纳", "电视柜", "衣柜", "书柜", "北欧", "现代", "储物"]
    }
}

STYLES = ["北欧", "现代简约", "轻奢", "日式", "美式", "中式", "工业风", "ins风"]
MATERIALS = ["实木", "布艺", "真皮", "金属", "玻璃", "岩板", "大理石", "藤编"]
COLORS = ["白色", "黑色", "灰色", "原木色", "胡桃色", "米色", "蓝色", "绿色"]


def generate_product(index: int, category: str) -> Dict[str, Any]:
    """生成单个商品数据"""
    cat_data = CATEGORIES[category]
    
    name = random.choice(cat_data["names"])
    style = random.choice(STYLES)
    material = random.choice(MATERIALS)
    color = random.choice(COLORS)
    
    # 组合商品名称
    full_name = f"{style}{color}{name}"
    
    # 组合描述
    desc_parts = random.sample(cat_data["descriptions"], min(3, len(cat_data["descriptions"])))
    description = "。".join(desc_parts) + "。"
    
    # 生成标签
    tags = list(set(
        random.sample(cat_data["tags"], min(4, len(cat_data["tags"]))) +
        [style, material, color]
    ))
    
    # 生成价格（根据类目不同）
    price_ranges = {
        "sofa": (1999, 15999),
        "bed": (1599, 12999),
        "table": (599, 8999),
        "chair": (299, 3999),
        "cabinet": (499, 6999)
    }
    min_price, max_price = price_ranges.get(category, (500, 5000))
    price = round(random.uniform(min_price, max_price), 2)
    
    return {
        "product_id": f"SKU{category.upper()}{index:05d}",
        "name": full_name,
        "description": description,
        "category": category,
        "price": price,
        "stock": random.randint(0, 500),
        "margin": round(random.uniform(0.15, 0.45), 2),
        "is_new": random.random() < 0.2,
        "popularity": random.randint(1, 100),
        "tags": tags,
        "image_url": f"https://example.com/images/{category}/{index}.jpg"
    }


def generate_products(count: int = 50) -> List[Dict[str, Any]]:
    """生成指定数量的商品数据"""
    products = []
    categories = list(CATEGORIES.keys())
    
    for i in range(count):
        category = categories[i % len(categories)]
        product = generate_product(i + 1, category)
        products.append(product)
    
    return products


def seed_data(count: int = 50, clear: bool = False):
    """导入示例数据到 ES 和 Milvus"""
    from app.config import get_config
    from app.services.embedding_service import EmbeddingService
    from app.services.milvus_service import MilvusService
    from app.services.elasticsearch_service import ElasticsearchService
    from app.services.index_service import IndexService
    
    config = get_config()
    
    logger.info("初始化服务...")
    embedding_service = EmbeddingService(config.EMBEDDING_MODEL)
    milvus_service = MilvusService(
        config.MILVUS_HOST, config.MILVUS_PORT,
        config.MILVUS_COLLECTION_NAME, config.MILVUS_DIMENSION
    )
    es_service = ElasticsearchService(
        config.ELASTICSEARCH_HOST, int(config.ELASTICSEARCH_PORT),
        config.ELASTICSEARCH_INDEX, config.ES_SCHEME
    )
    index_service = IndexService(embedding_service, milvus_service, es_service)
    
    # 清空数据（可选）
    if clear:
        logger.info("清空现有数据...")
        try:
            milvus_service.drop_collection()
            milvus_service._init_collection()
        except Exception as e:
            logger.warning(f"清空 Milvus 失败: {e}")
        
        try:
            es_service.es.indices.delete(index=config.ELASTICSEARCH_INDEX, ignore=[404])
            es_service._init_index()
        except Exception as e:
            logger.warning(f"清空 ES 失败: {e}")
    
    # 生成数据
    logger.info(f"生成 {count} 条示例数据...")
    products = generate_products(count)
    
    # 导入数据
    logger.info("导入数据到 Elasticsearch 和 Milvus...")
    result = index_service.index_products(products)
    
    logger.info(f"数据导入完成！成功: {result['indexed']}, 失败: {result['failed']}")
    
    # 显示统计
    stats = index_service.get_stats()
    logger.info(f"Milvus 向量数: {stats['milvus']['num_entities']}")
    logger.info(f"ES 文档数: {stats['elasticsearch']['docs_count']}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="语义搜索系统 - 示例数据导入脚本")
    parser.add_argument("--count", type=int, default=50, help="生成的商品数量 (默认: 50)")
    parser.add_argument("--clear", action="store_true", help="清空现有数据后再导入")
    args = parser.parse_args()
    
    print("")
    print("=" * 60)
    print("       语义搜索系统 - 示例数据导入")
    print("=" * 60)
    print("")
    
    try:
        seed_data(count=args.count, clear=args.clear)
        print("")
        print("=" * 60)
        print("  数据导入成功！可以开始测试搜索功能了")
        print("=" * 60)
        print("")
        print("测试命令示例：")
        print('  curl -X POST http://localhost:5000/api/v1/search \\')
        print('    -H "Content-Type: application/json" \\')
        print('    -d \'{"query": "适合小户型的舒适沙发", "limit": 5}\'')
        print("")
    except Exception as e:
        logger.error(f"数据导入失败: {e}")
        raise


if __name__ == "__main__":
    main()
