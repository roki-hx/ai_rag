from typing import Any

from pymilvus import MilvusClient,DataType

from app.infra.vectorstore import milvus_gateway
from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.logger import logger
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string


def validate_chunks_and_title(state: ImportGraphState) -> list[dict[str,Any]]:
    """
    校验并提取 state 中的 chunks 和 file_title
    功能：确保后续流程有有效的输入数据，缺失时提供兜底策略
    :param state: LangGraph 流程状态字典
    :return: (chunks列表, file_title字符串)
    """
    # 从 state 中获取核心数据
    embeddings_content:list[dict[str,Any]] = state.get("embeddings_content", [])
    file_title = state.get("file_title")

    # ===================== 校验 chunks =====================
    # 如果 chunks 为空，无法继续业务，直接抛出异常终止流程
    if not embeddings_content:
        logger.error("embeddings_content没有内容,无法继续业务!")
        raise ValueError("embeddings_content没有内容,无法继续业务!")

    # 返回校验后的数据
    return embeddings_content

def prepare_item_name_collection() -> None:
    """
    准备 Milvus 主体名称集合
    功能：检查集合是否存在，不存在则创建 schema 和索引
    :return: 无返回值
    """
    # 获取 Milvus 客户端
    milvus_client:MilvusClient  = milvus_gateway.client()

    # 获取集合名称（从配置中读取）
    collection_name = milvus_gateway.chunks_collection

    # 如果集合已存在，直接返回，无需重复创建
    if milvus_client.has_collection(collection_name=collection_name):
        logger.info(f"{collection_name}已经存在，不创建")
        return
    logger.info(f"{collection_name}不存在，进行集合的创建")
    # ===================== 创建 Schema =====================
    # 创建 schema，启用自动 ID 和动态字段
    schema = (milvus_client.create_schema(auto_id=True, enable_dynamic_field=True))

    # 添加主键字段：pk，INT64 类型，自增
    schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)

    # 添加文件标题字段：VARCHAR 类型，最大长度 512 nullable=True
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)

    # 添加主体名称字段：VARCHAR 类型，最大长度 512
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="part", datatype=DataType.INT8)

    # 添加稠密向量字段：FLOAT_VECTOR 类型，维度 1024
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)

    # 添加稀疏向量字段：SPARSE_FLOAT_VECTOR 类型
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    # ===================== 创建索引 =====================
    # 准备索引参数
    index_params = milvus_client.prepare_index_params()

    # 为稠密向量创建索引：使用 HNSW，metric_type 为 COSINE
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",#Flat 全盘搜索 100%   ivf_flat分桶  效率快 边界容易错  HNSW 分层图导航 精确效率低
        index_name="dense_vector_index",
        params={
            "M" : 64, #相邻最大节点数
            "efConstruction":100 #候选的节点数
        },
        metric_type="COSINE", # COSINE IP L2
    )

    # 为稀疏向量创建索引：使用 SPARSE_INVERTED_INDEX，算法为 DAAT_MAXSCORE
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",#倒排索引
        index_name="sparse_vector_index",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    # 创建集合并应用索引
    milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)


# @step_log("upsert_embeddings_content")
def upsert_embeddings_content(embeddings_content:list[dict[str,Any]]) -> None:
    """
    将主体名称及向量写入 Milvus 集合（先删后插，保证幂等性）
    功能：确保同一个 item_name 在集合中只有一条最新记录
    :param item_name: 主体名称
    :param file_title: 文件标题
    :param dense_vector: 稠密向量列表
    :param sparse_vector: 稀疏向量字典
    :return: 无返回值
    """
    # 获取 Milvus 客户端
    milvus_client = milvus_gateway.client()

    # 确保集合已创建
    file_title:str = embeddings_content[0].get("file_title")
    prepare_item_name_collection()

    # 对 item_name 进行转义处理，防止特殊字符导致注入攻击
    # safe_item_name = escape_milvus_string(embeddings_content)

    # ===================== 删除已有记录 =====================
    # 先删除已存在的相同 item_name 记录，保证幂等性
    milvus_client.delete(
        collection_name=milvus_gateway.chunks_collection,
        filter=f"file_title == '{file_title}'",
    )

    # ===================== 插入新记录 =====================
    # 插入包含完整信息的新记录
    milvus_client.insert(
        collection_name=milvus_gateway.chunks_collection,
        data=embeddings_content,
    )


def index_chunks(state: ImportGraphState) -> ImportGraphState:
    """
    入库服务：
    1. 准备集合 schema 和索引
    2. 根据 item_name 删除旧数据
    3. 批量插入新的 chunks
    4. 回写 chunk_id 等入库结果
    """
    embeddings_content = validate_chunks_and_title(state)

    upsert_embeddings_content(embeddings_content)

    logger.info(f"{embeddings_content[0].get('file_title')}文档对应的数据已经完成向量数据库的导入，导入的数量:{len(embeddings_content)}")

    return state