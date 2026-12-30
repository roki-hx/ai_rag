import json
from pathlib import Path

from app.shared.runtime.logger import node_log,step_log,logger
from app.shared.utils.task_utils import add_done_task, add_running_task
from app.process.import_.agent.state import ImportGraphState
# from app.rag.import_.entry_service import resolve_input_file

@step_log("resolve_input_file")
def resolve_input_file(state: ImportGraphState) -> ImportGraphState:
    """
    入口识别服务：
    1. 校验 local_file_path
    2. 识别文件类型（PDF / Markdown）
    3. 回写 is_pdf_read_enabled / is_md_read_enabled
    4. 回写 pdf_path / md_path / file_title
    """

    # 1. 获取文件本地路径
    local_file_path = state.get("local_file_path")

    # 2. 校验文件路径是否为空，为空则直接结束流程
    if not local_file_path:
        logger.warning("节点:resolve_input_file, 文件路径为空，直接终止当前导入流程")
        return state

    # 3. 识别文件类型并设置对应状态与路由开关
    if local_file_path.endswith(".md"):
        # Markdown 文件：启用 MD 处理链路，禁用 PDF 处理链路
        state["is_md_read_enabled"] = True
        state["is_pdf_read_enabled"] = False
        state["local_file_path"] = local_file_path
        state["md_path"] = local_file_path
    elif local_file_path.endswith(".pdf"):
        state["is_md_read_enabled"] = False
        state["is_pdf_read_enabled"] = True
        state["local_file_path"] = local_file_path
        state["pdf_path"] = local_file_path
    else:
    # 不支持的文件类型，直接终止流程
        logger.warning(
            f"节点:resolve_input_file, 不支持的文件类型: {local_file_path}，终止流程"
        )
        return state
    # 4. 自动提取文件标题（不带后缀） s
    state["file_title"] = Path(local_file_path).stem
    # 5. 返回补全后的状态
    return state