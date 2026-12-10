import json
import os
from app.process.import_.agent.main_graph import import_app
from app.process.import_.agent.state import create_default_state
from app.shared.runtime.logger import logger
from app.shared.utils.path_util import PROJECT_ROOT

logger.info("===== 开始测试 =====")

local_file_path = os.path.join(PROJECT_ROOT, "doc", "hl3070使用说明书.pdf")
initial_state = create_default_state(local_file_path=local_file_path)
final_state = None

for event in import_app.stream(initial_state):
    for key, value in event.items():
        logger.info(f"节点: {key}")
        final_state = value

logger.info(f"最终状态: {json.dumps(final_state, indent=4, ensure_ascii=False)}")

logger.info("图结构:")
import_app.get_graph().print_ascii()

logger.info("===== 测试结束 =====")