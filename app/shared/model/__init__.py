"""
共享模型统一出口。
"""
from app.shared.model.embedding_utils import  get_embedding_client
from app.shared.model.lm_utils import get_llm_client
from app.shared.model.reranker_utils import get_reranker_model

__all__ = [
    "get_embedding_client",
    "get_llm_client",
    "get_reranker_model",
]
