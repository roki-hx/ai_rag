from typing import Any

from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import EMBEDDING_BATCH_SIZE
from app.shared.model.embedding_utils import EmbeddingClient
from app.shared.runtime.logger import logger, step_log
from app.infra.llm import llm_provider

@step_log("validate_chunks_and_title")
def validate_chunks_and_title(state: ImportGraphState) -> list[dict[str,Any]]:
    """
    校验并提取 state 中的 chunks 和 file_title
    功能：确保后续流程有有效的输入数据，缺失时提供兜底策略
    :param state: LangGraph 流程状态字典
    :return: (chunks列表, file_title字符串)
    """
    # 从 state 中获取核心数据
    chunks:list[dict[str,Any]] = state.get("chunks", [])
    file_title = state.get("file_title")

    # ===================== 校验 chunks =====================
    # 如果 chunks 为空，无法继续业务，直接抛出异常终止流程
    if not chunks:
        logger.error("chunks没有内容,无法继续业务!")
        raise ValueError("chunks没有内容,无法继续业务!")

    # 返回校验后的数据
    return chunks



def resolve_input_file(state: ImportGraphState) -> ImportGraphState:
    """
    入口识别服务：
    1. 校验 local_file_path
    2. 识别文件类型（PDF / Markdown）
    3. 回写 is_pdf_read_enabled / is_md_read_enabled
    4. 回写 pdf_path / md_path / file_title
    """
    return state


def batch_generate_vector(chunks):
    for index in  range(0,len(chunks),5):
        current_chunks = chunks[index:index+EMBEDDING_BATCH_SIZE]
        content_list = [chunks.get("item_name") + "_" +chunks.get("content") for chunks  in  current_chunks]

        client:EmbeddingClient = llm_provider.embedding_model()

        result = client.embed_documents(content_list)
        dense_list = [item["dense_vector"] for item in result]
        sparse_list = [item["sparse_vector"] for item in result]

        for index,chunk in enumerate(current_chunks):
            chunk["dense_vector"] = dense_list[index]
            chunk["sparse_vector"] = sparse_list[index]
    logger.info(f"chunks已经批量生成了！{chunks[:2]}")


def generate_chunk_embeddings(state: ImportGraphState) -> ImportGraphState:
    """
    向量化服务：
    1. 读取 chunks
    2. 生成 dense_vector / sparse_vector
    3. 将向量结果补充回 chunks
    """
    chunks = validate_chunks_and_title(state)
    
    batch_generate_vector(chunks)

    state["embeddings_content"] = chunks

    return state