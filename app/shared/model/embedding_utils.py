
import requests
from typing import Optional

from app.shared.config.embedding_config import embedding_config


class EmbeddingClient:
    """BGE-M3 远程 Embedding 客户端"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: int = 120,
        batch_size: int = 8
    ):
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout

        # 使用 Session 复用 HTTP 连接
        self.session = requests.Session()
        self.session.headers.update({
            "X-API-Key": api_key,
            "Content-Type": "application/json"
        })

        self.base_url = base_url.rstrip("/")

    def embed_documents(self, texts: list[str]) -> list[dict]:
        """批量生成文档的 Dense 和 Sparse 向量"""

        if not texts:
            return []

        results = []

        # 分批请求，避免单次请求数据过大
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            response = self.session.post(
                f"{self.base_url}/embedding",
                json={"texts": batch},
                timeout=self.timeout
            )

            response.raise_for_status()

            data = response.json().get("data", [])

            if len(data) != len(batch):
                raise ValueError(
                    "Embedding 返回数量与输入文本数量不一致"
                )

            results.extend(data)

        return results

    def embed_query(self, text: str) -> dict:
        """生成单条查询文本的向量"""

        if not text or not text.strip():
            raise ValueError("查询文本不能为空")

        results = self.embed_documents([text])
        return results[0]

    def health_check(self) -> bool:
        """检查云端 Embedding 服务是否正常"""

        response = self.session.get(
            f"{self.base_url}/health",
            timeout=10
        )

        response.raise_for_status()

        return response.json().get("status") == "ok"

    def close(self):
        """关闭 HTTP Session"""
        self.session.close()


# 全局客户端实例
_embedding_client: Optional[EmbeddingClient] = None


def get_embedding_client() -> EmbeddingClient:
    """获取 Embedding 客户端，避免重复创建"""

    global _embedding_client

    if _embedding_client is None:
        _embedding_client = EmbeddingClient(
            base_url=embedding_config.bge_m3_url,
            api_key=embedding_config.bge_m3_api_key,
            model=embedding_config.bge_m3,
            timeout=embedding_config.timeout,
            batch_size=embedding_config.batch_size
        )

    return _embedding_client


def close_embedding_client():
    """统一关闭全局客户端"""

    global _embedding_client

    if _embedding_client is not None:
        _embedding_client.close()
        _embedding_client = None



if __name__ == '__main__':
    # from app.shared.clients.embedding_utils import get_embedding_client

    client = get_embedding_client()

    result = client.embed_query("什么是 RAG？")

    dense_vector = result["dense_vector"]

    sparse_vector = {
        int(k): float(v)
        for k, v in result["sparse_vector"].items()
    }
    print(result)
    print("Dense 维度：", len(dense_vector))
    print("Sparse 权重数量：", len(sparse_vector))