from app.shared.runtime.logger import logger,node_log
from app.shared.utils.task_utils import add_done_task, add_running_task
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.index_service import index_chunks

@node_log("node_import_milvus")
def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    """
    作用: 就是chunks存到milvus!
    入参: chunks
    出参: 不报错
    步骤:
          1. 日志+任务处理
          2. 参数校验(chunks不为空)
          3. 如果没有准备集合,我们创建集合(集合 schema indexs...)
          4. 删除旧数据根据item_name
          5. 插入本次的数据集合
          6. 日志+任务处理
    """
    # 入库是导入链最后一步，开始后意味着前面的解析、切分和向量化都已完成。
    add_running_task(state["task_id"], "node_import_milvus")
    # 具体的建集合、删旧数据、插入新切片逻辑都封装在 rag 层 service 中。
    state = index_chunks(state)
    add_done_task(state["task_id"], "node_import_milvus")
    return state