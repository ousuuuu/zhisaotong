import os

import streamlit as st
from dotenv import load_dotenv

from utils.path_tool import get_abs_path

st.set_page_config(page_title="智扫通")
st.title("智扫通")
st.caption("扫地机器人智能客服原型 · 文档问答与示例使用报告")

load_dotenv(get_abs_path(".env"))
if not os.getenv("ZHIPU_API_KEY", "").strip():
    st.info("请将 .env.example 复制为 .env 并填写 ZHIPU_API_KEY。然后按 README 构建知识库。")
    st.stop()

from agent.react_agent import ReactAgent
from utils.logger_handler import logger

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    st.chat_message(message["role"]).write(message["content"])

query = st.chat_input("例如：机器人回不到充电座怎么办？")
if query:
    st.chat_message("user").write(query)
    st.session_state["messages"].append({"role": "user", "content": query})
    with st.chat_message("assistant"), st.spinner("正在处理问题…"):
        try:
            answer = "".join(st.session_state["agent"].execute_stream(query))
        except Exception:
            logger.exception("客服请求失败")
            answer = "这次请求未完成，请检查模型配置或稍后重试。"
        answer = answer or "这次没有收到回答，请重试。"
        st.markdown(answer)
    st.session_state["messages"].append({"role": "assistant", "content": answer})
