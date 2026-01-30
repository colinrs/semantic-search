# 🔍 Semantic Search API

基于 Flask + Milvus + Elasticsearch + Redis 的**多模态语义搜索系统**，支持自然语言搜索和图像搜索。

## ✨ 功能特性

- 🧠 **语义搜索** - 基于 Sentence-BERT 理解自然语言查询意图
- 🖼️ **图像搜索** - 基于 CLIP 模型，上传图片搜索相似商品
- 🔄 **跨模态搜索** - 用文字描述搜索视觉相似的商品
- ⚡ **向量检索** - Milvus 高性能 ANN 近似最近邻搜索
- 📝 **全文检索** - Elasticsearch 过滤、排序、高亮
- 💾 **结果缓存** - Redis 缓存热门查询
- 🎯 **混合排序** - 语义分数 + BM25 + 商业权重

## 🚀 快速开始

### 1. 一键启动基础设施

```bash
# 启动 Milvus, Elasticsearch, Redis
./scripts/start.sh
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 初始化数据库

```bash
# 初始化 Milvus Collection
python scripts/init_milvus.py

# 导入示例数据（50条家具商品）
python scripts/seed_data.py --count 50
```

### 4. 启动应用

```bash
# 开发模式
flask run --host=0.0.0.0 --port=5000

# 生产模式
gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 "app:create_app()"
```

### 5. 测试搜索

```bash
curl -X POST http://localhost:5000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "适合小户型的舒适沙发", "limit": 5}'
```

## 📚 API 接口

### 语义搜索

```bash
POST /api/v1/search
{
  "query": "适合小户型的舒适沙发",
  "limit": 20,
  "offset": 0,
  "filters": {
    "category": "sofa",
    "price_range": {"min": 1000, "max": 5000},
    "in_stock": true
  }
}
```

### 图像搜索

```bash
POST /api/v1/search/image
{
  "image": "base64编码的图片...",
  "limit": 20,
  "filters": {"category": "sofa"}
}
```

### 跨模态搜索（文本→图像）

```bash
POST /api/v1/search/text-to-image
{
  "query": "红色皮质沙发",
  "limit": 20
}
```

### 商品索引

```bash
POST /api/v1/index/products
{
  "products": [
    {
      "product_id": "SKU12345",
      "name": "北欧风格小户型沙发",
      "description": "三人座布艺沙发，适合小空间",
      "category": "sofa",
      "price": 2999.00,
      "stock": 100,
      "margin": 0.3,
      "is_new": true,
      "popularity": 85,
      "tags": ["北欧风", "小户型", "布艺"]
    }
  ]
}
```

### 其他接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/v1/health` | GET | 健康检查 |
| `/api/v1/stats` | GET | 索引统计 |
| `/api/v1/products/{id}` | GET | 获取商品详情 |
| `/api/v1/index/products/{id}` | PUT | 更新商品 |
| `/api/v1/index/products` | DELETE | 批量删除商品 |
| `/api/v1/index/images` | POST | 批量索引图片 |
| `/api/v1/embed/text` | POST | 文本向量化 |
| `/api/v1/embed/image` | POST | 图像向量化 |

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client (Web/Mobile)                       │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Flask Web API Layer                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ Search API  │  │ Index API   │  │ Health/Stats API        │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
            ┌───────────────────┼───────────────────┐
            ▼                   ▼                   ▼
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
    │   Milvus    │    │Elasticsearch│    │    Redis    │
    │ (向量数据库) │    │ (全文检索)   │    │   (缓存)    │
    └─────────────┘    └─────────────┘    └─────────────┘
            │
    ┌───────┴───────┐
    ▼               ▼
┌────────┐    ┌────────┐
│ SBERT  │    │  CLIP  │
│ (文本)  │    │ (图像)  │
└────────┘    └────────┘
```

## 📁 项目结构

```
semantic-search/
├── app/
│   ├── __init__.py              # Flask 应用工厂
│   ├── config.py                # 配置管理
│   ├── api/
│   │   ├── routes.py            # API 路由
│   │   └── validators.py        # 请求验证
│   └── services/
│       ├── embedding_service.py       # 文本向量化 (SBERT)
│       ├── image_embedding_service.py # 图像向量化 (CLIP)
│       ├── milvus_service.py          # Milvus 服务
│       ├── elasticsearch_service.py   # ES 服务
│       ├── redis_service.py           # Redis 服务
│       ├── search_service.py          # 文本搜索
│       ├── image_search_service.py    # 图像搜索
│       ├── index_service.py           # 文本索引
│       └── image_index_service.py     # 图像索引
├── scripts/
│   ├── start.sh                 # 一键启动
│   ├── stop.sh                  # 停止服务
│   ├── init_milvus.py           # Milvus 初始化
│   └── seed_data.py             # 示例数据导入
├── tests/                       # 测试文件
├── docs/
│   └── tech_doc.md              # 技术文档
├── docker-compose.yml           # Docker 编排
└── requirements.txt             # Python 依赖
```

## ⚙️ 配置说明

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `FLASK_ENV` | development | 运行环境 |
| `MILVUS_HOST` | localhost | Milvus 地址 |
| `MILVUS_PORT` | 19530 | Milvus 端口 |
| `ELASTICSEARCH_HOST` | localhost | ES 地址 |
| `ELASTICSEARCH_PORT` | 9200 | ES 端口 |
| `REDIS_HOST` | localhost | Redis 地址 |
| `REDIS_PORT` | 6379 | Redis 端口 |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | 文本嵌入模型 |
| `CLIP_MODEL` | openai/clip-vit-base-patch32 | 图像嵌入模型 |

### 服务端口

| 服务 | 端口 | 说明 |
|------|------|------|
| Flask App | 5000 | Web API |
| Milvus | 19530 | 向量数据库 |
| Elasticsearch | 9200 | 全文检索 |
| Redis | 6379 | 缓存 |
| MinIO Console | 9001 | 对象存储管理 |

## 🧪 测试

```bash
# 运行所有测试
pytest

# 运行指定测试
pytest tests/test_services.py -v

# 带覆盖率
pytest --cov=app --cov-report=term-missing
```

## 📖 文档

详细技术文档请参考 [docs/tech_doc.md](docs/tech_doc.md)，包含：

- 搜索与向量化基础知识
- 核心服务详解
- API 接口文档
- 数据模型设计
- 混合排序策略
- 图像搜索模块

## 🛠️ 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| Web 框架 | Flask 3.0 | 轻量级 Web 框架 |
| 向量数据库 | Milvus 2.3 | 高性能向量检索 |
| 搜索引擎 | Elasticsearch 8.11 | 全文检索 |
| 缓存 | Redis 7 | 查询缓存 |
| 文本嵌入 | Sentence-BERT | all-MiniLM-L6-v2 (384维) |
| 图像嵌入 | CLIP | clip-vit-base-patch32 (512维) |
| 请求验证 | Pydantic | 数据校验 |

## 📄 License

MIT License
