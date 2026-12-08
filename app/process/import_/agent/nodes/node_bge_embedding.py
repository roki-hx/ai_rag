import os

from dotenv import load_dotenv

from app.shared.runtime.logger import logger,node_log
from app.shared.utils.task_utils import add_done_task, add_running_task
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.embedding_service import generate_chunk_embeddings

@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    作用: chunks - chunk - 生成稠密和稀疏向量
    细节: 1. 批量生成 embedding 8192  2. 语义增强 item_name + content  3. 批量处理(异常处理)
    """
    # 向量化节点开始后，会批量为所有切片补齐 dense/sparse 两类向量。
    add_running_task(state["task_id"], "node_bge_embedding")
    # 这里不关心模型细节，只负责衔接图状态和向量化 service。
    state = generate_chunk_embeddings(state)
    add_done_task(state["task_id"], "node_bge_embedding")
    return state