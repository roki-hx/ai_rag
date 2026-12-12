from pathlib import Path
import re
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject
from app.infra.llm import llm_provider
from app.infra.object_storage import minio_gateway
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import SUPPORTED_IMAGE_EXTENSIONS
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log
from mimetypes import guess_type
import base64

from app.shared.utils.rate_limit_utils import apply_api_rate_limit


@step_log("validate_and_data")
def validate_and_data(state:ImportGraphState)->tuple[Path,Path,str]:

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
    return image_name.lower() in {".jpg"}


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
        print(image_name)
        if image_file.suffix not in SUPPORTED_IMAGE_EXTENSIONS:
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
        logger.info(f"所有图片已处理完成，数量：{len(image_context_list)}")
    # 返回所有真正被使用的图片信息
    return image_context_list

@step_log("summarize_images")
def summarize_images(image_context_list, stem)->dict[str,str]:
    summary_dict:dict[str,str] = {}
    # 1. 通过 `llm_provider.vision_chat()` 获取视觉模型客户端
    vl_model = llm_provider.vision_chat()
    # 2. 对每张图片先调用 `apply_api_rate_limit()` 控制访问频率
    # 3. 调用 `load_prompt()` 渲染图片摘要提示词
    for image_context_list,image_file_path,image_content in image_context_list:
        image_prompt = load_prompt("image_summary",root_folder = stem,image_content=image_content)
        image_file_path_obj:Path = Path(image_file_path)
        # 4. 把图片字节转成 Base64 字符串
        image_base64:str = base64.b64encode(image_file_path_obj.read_bytes()).decode(encoding="utf-8")
        # 5. 构造 `HumanMessage` 多模态消息
        message = HumanMessage(
            content=[
                {
                    "type":"text",
                    "text":image_prompt
                 },
                {
                    "type":"image_url",
                    "image_url":{
                        "url":f"data:{guess_type(image_context_list)[0]};base64,{image_base64}"
                    }
                }
            ]
        )
        # 6. 调用模型生成图片摘要
        chains = vl_model | StrOutputParser()
        apply_api_rate_limit()
        result = chains.invoke([message])
        # 7. 返回 `{图片名: 图片摘要}` 字典
        summary_dict[image_context_list] = result
    return  summary_dict

@step_log("upload_images_and_replace")
def upload_images_and_replace(image_context_list:list[tuple[str, str, tuple[str, str]]], stem:str)->dict[str,str]:
    # 1. 通过 `minio_gateway.client()` 获取 MinIO 客户端
    minio_client = minio_gateway.client()
    # 2. 查询并删除当前文档在对象存储中的旧图片
    list_obj = minio_client.list_objects(
        bucket_name=minio_gateway.bucket_name,
        prefix=minio_gateway.image_dir[1:] + "/" + stem,
        recursive=True
    )
    delete_obj_list = [DeleteObject(obj.object_name) for obj in list_obj]
    errors = minio_client.remove_objects(
        bucket_name=minio_gateway.bucket_name,
        delete_object_list=delete_obj_list
    )
    for error in errors:
        logger.warning(f"删除图片出现问题：{error}")
    # 3. 将本次图片重新上传到 MinIO
    image_url_dict:dict[str,str] = {}
    for image_name,image_path,_ in image_context_list:
        try:
            minio_client.fput_object(
                bucket_name=minio_gateway.bucket_name,
                object_name=minio_gateway.image_dir + "/"+ stem + "/"  +  image_name,
                file_path=image_path,
                content_type=guess_type(image_name)[0]
            )
            # 4. 通过 `minio_gateway.build_image_url()` 生成公开访问地址
            url = minio_gateway.build_image_url(stem, image_name)
            image_url_dict[image_name] = url
            logger.debug(f"{image_name}已完成上传，对应地址是：{url}")
        except Exception as e:
            logger.warning(f"{image_name}上传失败，继续上传下一张图片！ ")
    return  image_url_dict
    # 5. 用 `![摘要](在线地址)` 替换原始 Markdown 图片引用
    # 6. 返回替换后的 Markdown 正文

@step_log("md_content_image_replace")
def md_content_image_replace(md_content,image_summaries_dict:dict[str,str], image_url_dict:dict[str,str])->str:
    """
        完成md_content的图片内容替换
    :param image_summaries_dict:图片名：总结
    :param image_url_dict: 图片名：url
    :return:
    """
    for image_name,image_summary  in image_summaries_dict.items():
        #获取图片url
        image_url = image_url_dict[image_name]
        #正则匹配出图片内容
        re1 = re.compile(r"\!\[.*?\]\(.*?"+ re.escape(image_name)+".*?\)")
        #替换图片内容
        md_content = re1.sub(lambda _:f"![{image_summary}]({image_url})",md_content)
        logger.debug(f"已经完成：{image_name}的替换，替换的描述为：{image_summary}，替换的地址为：{image_url}")
    return md_content


@step_log("backup_markdown")
def backup_markdown(new_md_content: str, md_path_obj: Path) -> str:
    """
    备份并保存【增强后的新 Markdown 文件】
    作用：不覆盖原始 MD 文件，生成一个 _new.md 的新版本，保证原始文件安全
    :param new_md_content: 图片增强、替换完成后的最新 MD 内容
    :param md_path_obj: 原始 MD 文件路径对象
    :return: 新 MD 文件的字符串路径
    """
    # 拼接新文件路径：原始文件名 + _new.md（例如：手册.md → 手册_new.md）
    new_md_path_obj = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")

    # 将新的 Markdown 内容写入文件，使用 UTF-8 编码保证中文不乱码
    new_md_path_obj.write_text(new_md_content, encoding="utf-8")

    # 返回新文件的字符串路径，存入 state 供后续节点使用
    return str(new_md_path_obj)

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
    # print(len(list(md_images_dir_path_obj.iterdir())))
    #2.是否有图片
    if (not md_images_dir_path_obj.is_dir()) or len(list(md_images_dir_path_obj.iterdir()))==0 :
        logger.warning("图片文件夹为空或者没有图片,无需后续处理!")
        return state

    image_context_list = scan_images(md_content, md_images_dir_path_obj)
    #2. 调用多模态模型生成图片说明
    image_summaries_dict:dict[str,str] = summarize_images(image_context_list, md_path_obj.stem)
    # 3. 上传图片到 MinIO 获取url地址
    image_url_dict:dict[str,str] = upload_images_and_replace(image_context_list, md_path_obj.stem)

    #4. 替换 md_content中的图片内容
    md_content_new = md_content_image_replace(md_content,image_summaries_dict,image_url_dict)

    state["md_content"] = md_content_new
    state["md_path"] = backup_markdown(md_content_new, md_path_obj)

    return state