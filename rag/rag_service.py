from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts


class RagSummarizeService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.chain = PromptTemplate.from_template(load_rag_prompts()) | chat_model | StrOutputParser()

    def rag_summarize(self, query: str) -> str:
        documents = self.retriever.invoke(query)
        if not documents:
            return "知识库中没有可用资料。请先构建索引，或补充产品资料。"
        context = "\n\n".join(
            f"来源 {doc.metadata.get('source', '未知')}\n{doc.page_content}" for doc in documents
        )
        return self.chain.invoke({"input": query, "context": context})
