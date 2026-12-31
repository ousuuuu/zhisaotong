"""
文件处理工具。

提供函数：
1. get_file_md5_hex：计算文件内容的 MD5，用于后续入库去重判断。
2. listdir_with_allowed_type：筛选目录中指定后缀的文件，返回路径元组。


本模块依赖项目中已有的 utils.logger_handler.logger。
"""

import os
import hashlib

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from utils.logger_handler import logger


def get_file_md5_hex(filepath: str) -> str | None:
    """计算文件的 MD5；成功返回字符串，失败返回 None。"""

    # 第一步：确认路径存在。
    if not os.path.exists(filepath):
        logger.error(f"[md5计算]文件{filepath}不存在")
        return None

    # 路径存在，也可能是目录，因此还需要确认它是文件。
    if not os.path.isfile(filepath):
        logger.error(f"[md5计算]路径{filepath}不是文件")
        return None

    # 创建 MD5 对象，后续每一块数据都交给同一个对象累计计算。
    md5_obj = hashlib.md5()

    # 每次最多读取 4096 字节，也就是 4 KiB。
    chunk_size = 4096

    try:
        # rb 表示以二进制读取；with 负责在离开代码块时关闭文件。
        with open(filepath, "rb") as f:
            # 每轮读取下一块并赋给 chunk。
            # 到文件末尾读到 b"" 时，条件为假，结束循环。
            while chunk := f.read(chunk_size):
                # 更新累计计算状态，不修改原文件。
                md5_obj.update(chunk)

        # 全部内容处理完后，取得由 32 个十六进制字符组成的 MD5 字符串。
        return md5_obj.hexdigest()

    except Exception as e:
        # 保留课程的行为：记录计算失败的原因，并返回 None。
        logger.error(f"计算文件{filepath}md5失败，{str(e)}")
        return None


def listdir_with_allowed_type(
    path: str,
    allowed_types: tuple[str, ...],
) -> tuple[str, ...]:
    """
    查看目录当前这一层，返回符合后缀的文件路径元组。

    allowed_types 示例：(".txt", ".pdf")。
    不递归查看子目录；后缀比较区分大小写。
    """

    # 先用列表收集结果，最后统一转换成元组。
    files = []

    if not os.path.isdir(path):
        logger.error(f"[listdir_with_allowed_type]{path}不是文件夹")

        # 失败时返回空结果，而不是返回后缀。
        return ()

    # os.listdir 返回当前目录中的条目名称，
    # 不包含前面的目录路径。
    for f in os.listdir(path):
        if f.endswith(allowed_types):
            files.append(os.path.join(path, f))

    return tuple(files)

def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    return PyPDFLoader(filepath, passwd).load()


def txt_loader(filepath: str) -> list[Document]:
    return TextLoader(filepath).load()
