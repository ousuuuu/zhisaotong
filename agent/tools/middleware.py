from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, before_model, dynamic_prompt, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from utils.logger_handler import logger
from utils.prompt_loader import load_report_prompts, load_system_prompts


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    tool_name = request.tool_call["name"]
    logger.info(f"[tool monitor]执行工具：{tool_name}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        result = handler(request)
    except Exception:
        logger.exception(f"[tool monitor]工具 {tool_name} 执行失败")
        raise

    if (
        tool_name == "fill_context_for_report"
        and isinstance(result, ToolMessage)
        and result.status == "success"
    ):
        request.runtime.context["report"] = True

    return result


@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> None:
    messages = state["messages"]
    logger.info(f"[log_before_model]即将调用模型，带有 {len(messages)} 条消息。")
    last_message = messages[-1]
    logger.debug(f"[log_before_model]{type(last_message).__name__} | {last_message.text.strip()}")


@dynamic_prompt
def report_prompt_switch(request: ModelRequest) -> str:
    if (request.runtime.context or {}).get("report", False):
        return load_report_prompts()
    return load_system_prompts()