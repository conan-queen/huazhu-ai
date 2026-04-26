"""
RAG 知识库模块
功能：文本分块 → bge-large-zh向量化 → FAISS存储 → 语义检索
"""
import os
import json
import pickle
import argparse
import numpy as np
from pathlib import Path
from typing import List, Tuple

# ---- 懒加载，避免未安装时import报错 ----
def _load_deps():
    from sentence_transformers import SentenceTransformer
    import faiss
    return SentenceTransformer, faiss


class HotelRAG:
    def __init__(self, embedding_model_path: str, faiss_index_path: str, chunk_size: int = 300, chunk_overlap: int = 50):
        self.embedding_model_path = embedding_model_path
        self.faiss_index_path = faiss_index_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index = None
        self.chunks = []          # 存储原始文本块
        self.chunk_metas = []     # 存储元数据（来源文件名等）
        self.embed_model = None

    def _get_embed_model(self):
        if self.embed_model is None:
            SentenceTransformer, _ = _load_deps()
            print(f"[RAG] 加载Embedding模型: {self.embedding_model_path}")
            self.embed_model = SentenceTransformer(self.embedding_model_path)
        return self.embed_model

    def _split_text(self, text: str, source: str = "unknown") -> List[dict]:
        """将长文本按固定大小分块，保留重叠"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end].strip()
            if len(chunk) > 20:  # 过滤过短的块
                chunks.append({"text": chunk, "source": source, "start": start})
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def build_index(self, knowledge_base_path: str):
        """
        构建向量索引
        支持 .txt / .json 格式的知识库文件
        """
        SentenceTransformer, faiss = _load_deps()
        model = self._get_embed_model()

        # 读取知识库
        all_chunks = []
        kb_path = Path(knowledge_base_path)

        if kb_path.suffix == ".txt":
            with open(kb_path, "r", encoding="utf-8") as f:
                text = f.read()
            all_chunks = self._split_text(text, source=kb_path.name)

        elif kb_path.suffix == ".json":
            with open(kb_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 支持 [{"question": "...", "answer": "..."}] 格式
            for item in data:
                combined = f"问：{item.get('question', '')}\n答：{item.get('answer', '')}"
                all_chunks.extend(self._split_text(combined, source=kb_path.name))

        if not all_chunks:
            print("[RAG] 警告：知识库为空！")
            return

        print(f"[RAG] 共分割出 {len(all_chunks)} 个文本块，开始向量化...")
        texts = [c["text"] for c in all_chunks]

        # 批量编码（bge-large-zh 需要加instruction前缀）
        embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,  # 归一化，方便用内积代替余弦相似度
            convert_to_numpy=True
        )

        # 构建FAISS IndexFlatIP（内积，等价于归一化后的余弦相似度）
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))

        # 保存索引和文本块
        os.makedirs(self.faiss_index_path, exist_ok=True)
        faiss.write_index(index, os.path.join(self.faiss_index_path, "index.bin"))
        with open(os.path.join(self.faiss_index_path, "chunks.pkl"), "wb") as f:
            pickle.dump(all_chunks, f)

        self.index = index
        self.chunks = all_chunks
        print(f"[RAG] 索引构建完成，共 {index.ntotal} 条向量，已保存至 {self.faiss_index_path}")

    def load_index(self):
        """加载已构建的索引"""
        _, faiss = _load_deps()
        index_file = os.path.join(self.faiss_index_path, "index.bin")
        chunks_file = os.path.join(self.faiss_index_path, "chunks.pkl")

        if not os.path.exists(index_file):
            raise FileNotFoundError(f"[RAG] 未找到索引文件: {index_file}，请先运行 build_index()")

        self.index = faiss.read_index(index_file)
        with open(chunks_file, "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[RAG] 索引加载成功，共 {self.index.ntotal} 条向量")

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float, str]]:
        """
        检索最相关的文本块
        返回: [(text, score, source), ...]
        """
        if self.index is None:
            self.load_index()

        model = self._get_embed_model()

        # 查询向量（bge-large-zh 查询时加前缀）
        query_with_prefix = f"为这个句子生成表示以用于检索相关文章：{query}"
        query_vec = model.encode(
            [query_with_prefix],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        # FAISS检索
        scores, indices = self.index.search(query_vec.astype(np.float32), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and score > 0.3:  # 相似度阈值过滤
                chunk = self.chunks[idx]
                results.append((chunk["text"], float(score), chunk.get("source", "知识库")))

        return results

    def format_context(self, results: List[Tuple[str, float, str]]) -> str:
        """将检索结果格式化为Prompt上下文"""
        if not results:
            return "（未检索到相关信息）"
        context_parts = []
        for i, (text, score, source) in enumerate(results, 1):
            context_parts.append(f"[参考{i}] {text}")
        return "\n\n".join(context_parts)


# ---- 直接运行时构建索引 ----
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="构建向量索引")
    args = parser.parse_args()

    from config import EMBEDDING_MODEL_PATH, FAISS_INDEX_PATH, KNOWLEDGE_BASE_PATH
    from config import CHUNK_SIZE, CHUNK_OVERLAP

    rag = HotelRAG(
        embedding_model_path=EMBEDDING_MODEL_PATH,
        faiss_index_path=FAISS_INDEX_PATH,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    if args.build:
        rag.build_index(KNOWLEDGE_BASE_PATH)
    else:
        # 测试检索
        rag.load_index()
        test_queries = [
            "全季酒店几点可以入住？",
            "华住会员积分怎么兑换？",
            "汉庭有没有早餐？",
        ]
        for q in test_queries:
            print(f"\n查询: {q}")
            results = rag.retrieve(q, top_k=3)
            for text, score, src in results:
                print(f"  [{score:.3f}] {text[:60]}...")
