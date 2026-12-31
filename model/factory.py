import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from utils.config_handler import rag_config
from utils.path_tool import get_abs_path

load_dotenv(get_abs_path(".env"))

api_key = os.getenv("ZHIPU_API_KEY", "").strip()
if not api_key:
    raise RuntimeError("请在 .env 中设置 ZHIPU_API_KEY。")

base_url = os.getenv("ZHIPU_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4"

chat_model = ChatOpenAI(
    model=rag_config["chat_model_name"],
    api_key=api_key,
    base_url=base_url,
    timeout=60,
    max_retries=1,
)
embedding_model = OpenAIEmbeddings(
    model=rag_config["embedding_model_name"],
    api_key=api_key,
    base_url=base_url,
    check_embedding_ctx_length=False,
    chunk_size=10,
    model_kwargs={"encoding_format": "float"},
    request_timeout=60,
    max_retries=1,
)
