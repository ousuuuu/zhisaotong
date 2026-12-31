from langchain.agents import create_agent
from langchain_core.messages import AIMessage

from agent.tools.agent_tools import fetch_external_data, fill_context_for_report, rag_summarize
from agent.tools.middleware import log_before_model, monitor_tool, report_prompt_switch
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[rag_summarize, fetch_external_data, fill_context_for_report],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
        )

    def execute_stream(self, query: str):
        """Yield the final assistant text after the tool steps are complete."""
        answer = ""
        for state in self.agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            stream_mode="values",
            context={"report": False},
        ):
            last_message = state["messages"][-1]
            if isinstance(last_message, AIMessage) and not last_message.tool_calls:
                answer = last_message.text
        if answer:
            yield answer
