import re
import json
from pathlib import Path
from typing import Any

from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import CHUNK_MAX_SIZE, CHUNK_SIZE
from app.shared.runtime.logger import logger, step_log
from langchain_text_splitters import RecursiveCharacterTextSplitter

@step_log("validate_get_data")
def validate_get_data(state)-> tuple[str,str]:
    md_content:str = state.get("md_content")
    file_title:str = state.get("file_title")
    md_path:str  = state.get("md_path")

    if not md_content:
        if not file_title or Path(md_path).is_file():
            logger.error(f"md_content内容为空，md_path也为空没有对应文件，请检查！")
            raise ValueError(f"md_content内容为空，md_path也为空没有对应文件，请检查！")
        md_content= Path(md_path).read_text(encoding="utf-8")
        state["md_content"] = md_content
    if not file_title:
        file_title = Path(md_path).stem or "default"
        logger.warning(f"file_title为空，默认值：{file_title}")
        state["file_title"] = file_title

    #清洗替换不同系统之间的换行符不一致问题，统一换成\n
    md_content = md_content.replace("\r\n","\n").replace("\r","\n")

    return md_content,file_title

@step_log("split_content_by_title")
def split_content_by_title(md_content, file_title):
    """
    根据标题进行切割
    :param md_content:
    :param file_title:
    """
    #方案1：不考虑代码、孤儿行、父子标题，只考虑单独标题，
        #思路：根据换行符\n 一行一行进行切割，判断是否是标题，是内容则记录当前行，是标题则结算。
    #方案2：考虑父子标题
        # #xx ##xxxx ###xxxxx 标题累加  碰到第二个标题就合并
    #方案3：考虑代码块
        #设置一个是否代码块的状态 默认：False ->~~~ Ture -> ~~~False
    #方案4：考虑孤儿数据
    chunks:list[dict[str,Any]] = []
    current_title:str | None = None
    current_title_lines:list[str] = []
    is_code:bool = False # 代码状态

    re_title = re.compile(r"^\s*#{1,6}\s.*")

    md_content_lines:list[str] = md_content.split("\n")
    #循环处理每行数据
    for line in md_content_lines:
        line_strip = line.strip()#去除空格
        if not line_strip:
            logger.debug(f"当前行为空行，不用处理")
            continue
        if line_strip.startswith("```") or line_strip.startswith("~~~"):
            current_title_lines.append(line_strip)
            is_code = not is_code
            continue
        if not is_code and re_title.match(line_strip):
            #是标题，当前标题不为空
            if  current_title and len(current_title_lines)>1:
                chunks.append(
                    {
                        "title":current_title,
                        "content":"\n".join(current_title_lines),
                        "file_title": file_title
                    }
                )
            #连续标题
            if current_title and len(current_title_lines)==1:
                current_title = current_title + "_" + line_strip
                current_title_lines = [current_title]
                continue

            #考虑孤儿数据（当前标题为空，但是有内容）
            if not current_title and len(current_title_lines)>0:
                #是孤儿数据
                current_title_lines.append(line_strip)
            else:
                #不是孤儿数据
                current_title = line_strip
                current_title_lines= [line_strip]
        else:#不是标题
            current_title_lines.append(line_strip)
    #4.最后一行没有结算
    if len(current_title_lines) >1:
        chunks.append(
            {
                "title": current_title,
                "content": "\n".join(current_title_lines),
                "file_title": file_title

            }
        )
    logger.info(f"已经完成根据标题进行的切割，切割的块数量为{len(chunks)}")
    return chunks


@step_log("refine_chunks")
def refine_chunks(
    sections: list[dict],
    max_len: int = CHUNK_MAX_SIZE,
    min_len: int = CHUNK_SIZE,
) -> list[dict]:
    """
    【切块精细化处理】RAG 核心优化步骤
    作用：把按标题切好的块，进一步调整成【长度标准、适合入库】的块
    流程：
        1. 太长的块 → 拆分（不超过 max_len）
        2. 太短的块 → 合并（不低于 min_len）
        3. 统一补全字段（part、parent_title）
    返回：最终标准、可用的切块列表
    """
    # 如果最大长度配置无效，直接返回原始切块，不做处理
    if not max_len or max_len <= 0:
        logger.warning(f"步骤4：Chunk最大长度配置无效（{max_len}），跳过精细化处理")
        return sections

    # 存储处理后的中间切块
    refined_split = []

    # 遍历所有按标题切好的块
    for sec in sections:
        # 拆分过长的块，并加入结果列表
        refined_split.extend(_split_long_section(sec, max_len))

    # 合并过短的块，得到最终符合长度要求的切块
    final_sections = _merge_short_sections(refined_split, min_length=min_len, max_length=max_len)

    # 统一给所有块补全字段（方便后续检索、溯源、展示）
    for sec in final_sections:
        # 给切块编号：同一标题下的第 N 部分，默认 0
        if "part" not in sec:
            sec["part"] = 0
        # 记录父标题：用于溯源属于哪个大章节
        if not sec.get("parent_title"):
            sec["parent_title"] = sec.get("title") or ""

    # 返回最终标准化的切块
    return final_sections


@step_log("backup_chunks")
def backup_chunks(chunks: list[dict], md_path: str) -> None:
    """
    备份文档切块结果到本地 JSON 文件
    作用：持久化保存切块数据，方便调试、校验、回溯，避免重复处理
    :param chunks: 文档切块后的列表数据
    :param md_path: 原始 Markdown 文件路径（用于确定保存目录）
    """
    # 在 MD 文件所在目录下，生成 chunks.json 保存路径
    chunks_json_path = Path(md_path).parent / "chunks.json"

    # 将切块列表转为格式化 JSON 并写入文件
    # ensure_ascii=False：保证中文正常显示不转义
    # indent=4：格式化缩进，方便人工查看
    chunks_json_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=4), encoding="utf-8")

    # with open(chunks_json_path, "w", encoding="utf-8") as f:
    # json.dump(chunks, f, ensure_ascii=False, indent=4)


def split_document(state: ImportGraphState) -> ImportGraphState:
    """
    文档切分服务：
    1. 按标题层级做一级粗切
    2. 对超长文本做二次细切
    3. 构造 chunks 列表
    4. 回写 chunks
    """
    #1.参数校验
    md_content,file_title =validate_get_data(state)
    #2.根据语义（标题）切割
    chunks:list[dict[str,Any]] = split_content_by_title(md_content,file_title)
    # 3. 优化切块：对过长的块再次拆分、过短的块过滤，保证符合向量库入库标准
    # CHUNK_MAX_SIZE：块最大长度；CHUNK_SIZE：块最小有效长度
    chunks = refine_chunks(chunks, max_len=CHUNK_MAX_SIZE, min_len=CHUNK_SIZE)

    # 4. 备份切块结果到本地文件（方便调试、审计、回溯）
    backup_chunks(chunks, state["md_path"])

    # 5. 将最终合格的切块列表写入流程状态，传递给下游节点（向量化/入库）
    state["chunks"] = chunks

    # 6. 返回更新后的状态
    return state


def _split_long_section(section: dict[str, Any], max_length: int = CHUNK_MAX_SIZE) -> list[dict[str, Any]]:
    """
    内部工具函数：拆分【过长的文本块】，保证单个chunk不超过最大长度限制
    核心逻辑：
        1. 检查内容长度，不长则直接返回
        2. 标题单独保留，只拆分正文内容
        3. 使用语义化拆分器，按段落、句子拆分，保证语义完整
    :param section: 待拆分的切块（包含title、content等）
    :param max_length: 单个块最大字符长度
    :return: 拆分后的子块列表
    """
    # 获取块的正文内容
    content = section.get("content", "") or ""
    content_len = len(content)
    # 如果内容长度未超限，无需拆分，直接返回原块
    if len(content) <= max_length:
        return [section]

    # 统一换行符格式，避免不同系统换行符导致拆分异常
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    # 获取当前块的标题
    title = section.get("title", "") or ""

    # 拼接标题前缀（标题+换行），这部分会占用长度，需要预留空间
    prefix = f"{title}\n\n" if title else ""
    # 计算正文可使用的最大长度（总长度 - 标题占用长度）
    available_len = max_length - len(prefix)

    # 如果预留后正文无可用长度，直接返回原块，不拆分
    if available_len <= 0:
        return [section]

    # 提取纯正文内容：如果正文以标题开头，剔除标题部分，只保留内容
    body = content
    if title and body.lstrip().startswith(title):
        body = body[len(title):].lstrip()  # 直接切掉标题长度

    # 初始化递归字符拆分器（LangChain官方工具）
    # 按 段落→换行→句子→空格 优先级拆分，保证语义完整性
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=available_len,       # 拆分后的正文最大长度
        chunk_overlap=0,                # 块之间无重叠
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
    )

    sub_sections = []
    # 遍历拆分后的正文片段，生成子块
    for idx, chunk in enumerate(splitter.split_text(body), start=1):
        text = chunk.strip()
        # 跳过空内容
        if not text:
            continue

        # 拼接完整内容：标题 + 拆分后的正文
        full_text = (prefix + text).strip()

        # 构造子块，保留溯源信息，添加分区编号
        sub_sections.append({
            "title": f"{title}-{idx}" if title else f"chunk-{idx}",  # 子标题：原标题-序号
            "content": full_text,                                    # 完整内容
            "parent_title": title,                                   # 父标题（用于溯源）
            "part": idx,                                             # 序号（同一章节下的第N部分）
            "file_title": section.get("file_title"),                 # 文档原始标题
        })

    # 返回拆分完成的所有子块
    return sub_sections

def _merge_short_sections(
    sections: list[dict[str, Any]],
    min_length: int = CHUNK_SIZE,
    max_length: int = CHUNK_MAX_SIZE,
) -> list[dict[str, Any]]:
    """
    内部工具函数：合并【过短的文本块】，避免碎片内容
    核心规则：
        1. 只有长度 < 最小长度 的短块才会被合并
        2. 必须是**同一个父标题/章节**下的内容才会合并（保证语义相关）
        3. 合并后不能超过最大长度，避免再次超长
        4. 自动去重重复标题，保证内容干净
    :param sections: 待合并的文本块列表
    :param min_length: 最小长度阈值，低于此值视为短块
    :param max_length: 最大长度阈值，合并后不能超限
    :return: 合并完成后的规整文本块列表
    """
    # 空列表直接返回
    if not sections:
        return []

    # 存储最终合并完成的块
    merged_sections:list[dict[str, Any]] = []
    # 当前正在累积合并的块
    current_chunk = None

    # 遍历所有待处理的块
    for sec in sections:
        # 初始化：第一个块直接作为当前块
        if current_chunk is None:
            current_chunk = sec
            continue

        # 获取当前块的内容
        current_content = current_chunk.get("content", "")
        # 判断：当前块是否过短
        is_current_short = len(current_content) < min_length
        # 判断：当前块 和 下一个块 是否属于同一个父章节（保证语义相关）
        is_same_parent = current_chunk.get("parent_title") == sec.get("parent_title")

        # ===================== 满足条件：执行合并 =====================
        if is_current_short and is_same_parent:
            # 获取父标题，用于去重
            parent_title = sec.get("parent_title", "")
            next_content = sec["content"]

            # 如果下一个块内容以父标题开头，剔除重复标题，避免冗余
            if parent_title and next_content.startswith(parent_title):
                next_content = next_content[len(parent_title):].lstrip()

            # 拼接合并后的内容
            merged_content = current_content + "\n\n" + next_content
            # 判断：合并后是否会超过最大长度限制
            will_exceed_max = max_length > 0 and len(merged_content) > max_length

            # 如果合并会超长 → 不合并，保存当前块，将下一个块作为新的当前块
            if will_exceed_max:
                merged_sections.append(current_chunk)
                current_chunk = sec
                continue

            # 执行合并：更新当前块内容
            current_chunk["content"] = merged_content
            # 同步序号信息（可选，用于溯源）
            if "part" in sec:
                current_chunk["part"] = sec["part"]

        # ===================== 不满足合并条件：直接保存当前块 =====================
        else:
            merged_sections.append(current_chunk)
            current_chunk = sec

    # 循环结束，把最后一个当前块加入结果
    if current_chunk is not None:
        merged_sections.append(current_chunk)

    # 返回合并完成的规整块列表
    return merged_sections




def test_refine_chunks_demo():
    sections = [
        {
            "title": "## 功能说明",
            "content": "## 功能说明\n\n" + "A" * 800 + "\n"+ "B"* 400,
            "file_title": "demo",
        },
        {
            "title": "## 参数说明",
            "content": "## 参数说明\n\n参数1：xxx",
            "file_title": "demo",
        },
    ]
    result = refine_chunks(sections, max_len=700, min_len=600)
    print(result)



if __name__ == '__main__':
    test_refine_chunks_demo()