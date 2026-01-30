import redis
from typing import Optional, Dict, Any
import json
import logging

logger = logging.getLogger(__name__)


class RedisService:
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0, ttl: int = 300):
        self.host = host
        self.port = port
        self.db = db
        self.ttl = ttl
        self._connect()

    def _connect(self):
        self.client = redis.Redis(
            host=self.host,
            port=self.port,
            db=self.db,
            decode_responses=True
        )
        logger.info(f"Connected to Redis at {self.host}:{self.port}")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        try:
            value = self.client.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            logger.error(f"Redis get error: {e}")
            return None

    def set(self, key: str, value: Dict[str, Any], ttl: int = None) -> bool:
        try:
            self.client.setex(
                key,
                ttl or self.ttl,
                json.dumps(value)
            )
            return True
        except Exception as e:
            logger.error(f"Redis set error: {e}")
            return False

    def delete(self, key: str) -> bool:
        try:
            self.client.delete(key)
            return True
        except Exception as e:
            logger.error(f"Redis delete error: {e}")
            return False

    def clear_pattern(self, pattern: str) -> int:
        try:
            keys = self.client.keys(pattern)
            if keys:
                return self.client.delete(*keys)
            return 0
        except Exception as e:
            logger.error(f"Redis clear_pattern error: {e}")
            return 0

    def ping(self) -> bool:
        try:
            return self.client.ping()
        except Exception:
            return False
