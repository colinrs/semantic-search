import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    FLASK_APP = os.getenv("FLASK_APP", "app")
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")

    MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
    MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "product_embeddings")
    MILVUS_DIMENSION = 384

    ELASTICSEARCH_HOST = os.getenv("ELASTICSEARCH_HOST", "localhost")
    ELASTICSEARCH_PORT = os.getenv("ELASTICSEARCH_PORT", "9200")
    ELASTICSEARCH_INDEX = os.getenv("ELASTICSEARCH_INDEX", "products")
    ES_SCHEME = os.getenv("ES_SCHEME", "http")

    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = os.getenv("REDIS_PORT", "6379")
    REDIS_DB = os.getenv("REDIS_DB", "0")

    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # CLIP 图像模型配置
    CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
    IMAGE_DIMENSION = 512  # CLIP ViT-Base 输出维度

    SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "100"))
    SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT", "20"))
    SEARCH_CACHE_TTL = int(os.getenv("SEARCH_CACHE_TTL", "300"))

    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")


class ProductionConfig(Config):
    FLASK_ENV = "production"
    DEBUG = False


class DevelopmentConfig(Config):
    FLASK_ENV = "development"
    DEBUG = True


class TestingConfig(Config):
    FLASK_ENV = "testing"
    TESTING = True
    DEBUG = True


CONFIG_MAP = {
    "production": ProductionConfig,
    "development": DevelopmentConfig,
    "testing": TestingConfig,
}


def get_config(env: str = None) -> Config:
    if env is None:
        env = os.getenv("FLASK_ENV", "development")
    return CONFIG_MAP.get(env, DevelopmentConfig)()
