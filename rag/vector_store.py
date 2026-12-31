from pathlib import Path

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embedding_model
from utils.config_handler import chroma_config
from utils.file_handler import get_file_md5_hex, pdf_loader, txt_loader
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_config["collection_name"],
            embedding_function=embedding_model,
            persist_directory=get_abs_path(chroma_config["persist_directory"]),
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_config["chunk_size"],
            chunk_overlap=chroma_config["chunk_overlap"],
            separators=chroma_config["separators"],
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_config["k"]})

    def load_documents(self) -> int:
        """Index TXT and PDF documents and return the number of new chunks."""
        data_dir = Path(get_abs_path(chroma_config["data_path"]))
        allowed = set(chroma_config["allow_knowledge_file_type"])
        loaders = {".txt": txt_loader, ".pdf": pdf_loader}
        added = 0
        for path in sorted(data_dir.iterdir()):
            suffix = path.suffix.lower()
            if not path.is_file() or suffix not in allowed:
                continue

            fingerprint = get_file_md5_hex(str(path))
            if not fingerprint:
                raise RuntimeError(f"无法读取知识库文件 {path.name}")
            chunks = self.splitter.split_documents(loaders[suffix](str(path)))
            chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
            for chunk in chunks:
                chunk.metadata["source"] = path.name
            ids = [f"{fingerprint}-{index}" for index in range(len(chunks))]
            if not ids:
                continue

            existing = set(self.vector_store.get(ids=ids, include=[])["ids"])
            pending = [(doc_id, chunk) for doc_id, chunk in zip(ids, chunks) if doc_id not in existing]
            if pending:
                self.vector_store.add_documents(
                    [chunk for _, chunk in pending],
                    ids=[doc_id for doc_id, _ in pending],
                )
                added += len(pending)
                logger.info("已写入 %s 的 %d 个片段", path.name, len(pending))
        return added


if __name__ == "__main__":
    count = VectorStoreService().load_documents()
    print(f"知识库准备完成，新增 {count} 个片段。")
