"""
Embedding 配置模块，负责读取向量模型相关环境变量。
"""
from dataclasses import dataclass

from app.shared.config.common import env_int, env_str


@dataclass
class EmbeddingConfig:
    bge_m3_url: str
    bge_m3_api_key:str
    timeout:int
    batch_size:int
    # bge_m3_path: str
    bge_m3: str
    # bge_device: str
    # bge_fp16: bool

embedding_config = EmbeddingConfig(
    bge_m3_url=env_str("EMBEDDING_API_URL"),
    bge_m3_api_key=env_str("EMBEDDING_API_KEY"),
    timeout=env_int("EMBEDDING_TIMEOUT"),
    batch_size=env_int("EMBEDDING_BATCH_SIZE"),
    # bge_m3_path=env_str("BGE_M3_PATH"),
    bge_m3=env_str("BGE_M3"),
    # bge_device=env_str("BGE_DEVICE"),
    # bge_fp16=env_bool("BGE_FP16"),
)
