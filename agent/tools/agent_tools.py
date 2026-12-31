from csv import DictReader
from functools import lru_cache

from langchain_core.tools import tool

from rag.rag_service import RagSummarizeService
from utils.config_handler import agent_config
from utils.path_tool import get_abs_path


@lru_cache(maxsize=1)
def get_rag_service() -> RagSummarizeService:
    return RagSummarizeService()


@tool
def rag_summarize(query: str) -> str:
    """从扫地机器人示例知识库检索资料并汇总，适用于产品使用和故障排查。"""
    return get_rag_service().rag_summarize(query)


@tool
def fetch_external_data(user_id: str, month: str) -> str:
    """从本地演示 CSV 查询使用记录，月份格式为 YYYY-MM。默认样例为 demo-001 和 2025-01。"""
    with open(get_abs_path(agent_config["external_data_path"]), encoding="utf-8", newline="") as handle:
        for row in DictReader(handle):
            if row["user_id"] == user_id and row["month"] == month:
                return (
                    f"演示记录 {user_id} {month}\n"
                    f"清扫次数 {row['runs']}\n"
                    f"累计时间 {row['minutes']} 分钟\n"
                    f"清扫面积 {row['area_sqm']} 平方米\n"
                    f"备注 {row['note']}"
                )
    return "没有找到对应月份的演示记录。"


@tool
def fill_context_for_report() -> str:
    """在开始生成使用报告时调用，通知中间件切换到报告提示词。"""
    return "已进入使用报告流程。"
