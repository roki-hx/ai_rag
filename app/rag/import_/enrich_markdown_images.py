from pathlib import Path
from typing import re

from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import SUPPORTED_IMAGE_EXTENSIONS
from app.shared.runtime.logger import logger, step_log

@step_log("validate_and_data")
def validate_and_data(state:ImportGraphState):

    md_path = state.get("md_path")
    # 1.非空校验
    if not md_path:
        logger.error(f"输入文件{md_path}为空")
        raise ValueError(f"md_path:{md_path}的参数值为空,无法读取文件!")
    md_path_obj = Path(md_path)
    # 2.存在校验
    if not md_path_obj.is_file():
        logger.error(f"md_path:{md_path}文件不存在，业务无法继续")
        raise FileNotFoundError(f"md_path:{md_path}文件不存在，业务无法继续")
    # 3.读取 md_content
    md_content = md_path_obj.read_text(encoding="utf-8")
    state["md_content"] = md_content
    # 5.获取md对用的images文件夹地址
    md_images_dir_path_obj: Path = md_path_obj.parent / "images"
    # 6.返回参数
    return md_path_obj,md_images_dir_path_obj,md_content


def is_supported_image(image_name):
    """
    判断文件是否为支持的图片格式
    :param image_name: 文件名（含后缀）
    :return: 是支持的图片返回 True，否则 False
    """
    return image_name.lower() in SUPPORTED_IMAGE_EXTENSIONS


@step_log("scan_images")
def scan_images(md_content: str, images_path_obj: Path) -> list[tuple[str, str, tuple[str, str]]]:
    """
    扫描图片目录 + Markdown 内容，找出【真正被MD引用的图片】，并提取图片上下文
    作用：只处理真正用到的图片，过滤无效文件，同时截取上下文给视觉模型做摘要

    :param md_content: Markdown 文本内容
    :param images_path_obj: 图片所在文件夹路径
    :return: 列表 -> (图片名, 图片完整路径, (上文100字符, 下文100字符))
    """
    # 存储最终筛选出的【有效图片 + 上下文信息】
    image_context_list: list[tuple[str, str, tuple[str, str]]] = []
    # 遍历图片目录下的所有文件
    for image_file in images_path_obj.iterdir():
        image_name = image_file.name
        # 1. 过滤：不是支持的图片格式直接跳过
        if not is_supported_image(image_name):
            logger.warning(f"{image_name}不是图片,无需处理,跳过本次!!")
            continue
        # 2. 正则匹配：在 MD 内容中查找是否引用了当前图片
        # 匹配格式：![任意描述](路径/图片名)
        rep = re.compile(r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        match_obj = rep.search(md_content)
        # 图片存在，但 MD 里没用到 → 跳过
        if not match_obj:
            logger.warning(f"{image_name}没有在md中使用,跳过本次处理!")
            continue
        # 3. 获取图片在 MD 中的位置（起始、结束下标）
        start, end = match_obj.span()
        # 4. 截取图片【上方100字符】作为上文（防止越界）
        pre_context = md_content[max(start - 100, 0):start]
        # 5. 截取图片【下方100字符】作为下文（防止越界）
        pos_context = md_content[end:min(end + 100, len(md_content))]
        # 6. 把有效信息加入结果列表
        # 格式：(图片名, 图片完整路径, (上文, 下文))
        image_context_list.append((image_name, str(image_file), (pre_context, pos_context)))

    # 返回所有真正被使用的图片信息
    return image_context_list


@step_log("enrich_markdown_images")
def enrich_markdown_images(state: ImportGraphState) -> ImportGraphState:
    """
    Markdown 图片增强服务：
    1. 扫描 Markdown 中的图片
    2. 调用多模态模型生成图片说明
    3. 上传图片到 MinIO
    4. 替换 Markdown 图片地址并回写 md_content
    """
    #1.获取参数校验
    md_path_obj,md_images_dir_path_obj,md_content = validate_and_data(state)
    #2.是否有图片
    if (not md_images_dir_path_obj.is_dir()) or len(list[md_images_dir_path_obj.iterdir()]) :
        logger.warning("图片文件夹为空或者没有图片,无需后续处理!")
        return state

    return state