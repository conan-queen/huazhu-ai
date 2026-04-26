"""
CLIP 以图搜房模块
功能：用户上传房间图片 → CLIP编码 → 与房型图片库做余弦相似度匹配 → 返回Top-K
"""
import os
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image


class CLIPRoomSearch:
    def __init__(self, model_name: str = "ViT-B/32", image_db_path: str = "knowledge_base/room_images"):
        self.model_name = model_name
        self.image_db_path = image_db_path
        self.model = None
        self.preprocess = None
        self.room_features = None  # (N, D) numpy array
        self.room_metadata = []    # [{"room_type": ..., "brand": ..., "image_path": ...}]

    def _load_model(self):
        if self.model is None:
            try:
                import clip
                import torch
                self.device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
                self.model, self.preprocess = clip.load(self.model_name, device=self.device)
                print(f"[CLIP] 模型加载成功: {self.model_name} on {self.device}")
            except ImportError:
                print("[CLIP] 未安装CLIP库，请执行: pip install git+https://github.com/openai/CLIP.git")
                raise

    def build_image_db(self, image_dir: str = None):
        """
        构建房型图片向量库
        图片目录结构：
        room_images/
        ├── 全季_景观大床房_1.jpg
        ├── 全季_高级大床房_1.jpg
        ├── 汉庭_标准大床房_1.jpg
        └── ...
        
        命名规范：{品牌}_{房型}_{序号}.jpg
        """
        import torch

        self._load_model()
        if image_dir is None:
            image_dir = self.image_db_path

        img_dir = Path(image_dir)
        if not img_dir.exists():
            print(f"[CLIP] 图片目录不存在: {image_dir}")
            print("[CLIP] 将使用文本描述作为备选方案（Text-Image检索）")
            self._build_text_db()
            return

        image_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
        if not image_paths:
            print("[CLIP] 图片目录为空，使用文本描述备选方案")
            self._build_text_db()
            return

        print(f"[CLIP] 开始编码 {len(image_paths)} 张图片...")
        features_list = []
        metadata_list = []

        for img_path in image_paths:
            try:
                img = self.preprocess(Image.open(img_path)).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    feat = self.model.encode_image(img)
                    feat = feat / feat.norm(dim=-1, keepdim=True)  # 归一化
                features_list.append(feat.cpu().numpy())

                # 解析文件名获取元数据
                name = img_path.stem
                parts = name.split("_")
                metadata_list.append({
                    "room_type": parts[1] if len(parts) > 1 else "未知房型",
                    "brand": parts[0] if len(parts) > 0 else "华住",
                    "image_path": str(img_path)
                })
            except Exception as e:
                print(f"[CLIP] 跳过图片 {img_path}: {e}")

        if features_list:
            self.room_features = np.vstack(features_list)
            self.room_metadata = metadata_list
            self._save_db()
            print(f"[CLIP] 图片库构建完成，共 {len(metadata_list)} 条")
        else:
            self._build_text_db()

    def _build_text_db(self):
        """
        无真实图片时的备选方案：
        使用CLIP文字描述代替图片向量（Text-Image跨模态检索）
        """
        import torch

        self._load_model()
        room_descriptions = {
            "全季_景观大床房": "bright modern hotel room with large window city view minimalist white decor",
            "全季_高级大床房": "clean modern hotel room with king size bed wooden floor warm lighting",
            "全季_双床房": "modern hotel twin room two single beds clean minimalist style",
            "汉庭_标准大床房": "budget hotel room simple clean white bedding small double bed",
            "汉庭_高级大床房": "economy hotel superior room king bed light wood furniture clean",
            "桔子_精品大床房": "boutique hotel room artistic design colorful accent wall wooden floor",
            "漫心_豪华大床房": "luxury hotel room premium furniture marble bathroom king bed elegant",
        }

        print("[CLIP] 构建文本描述向量库（备选方案）...")
        features_list = []
        metadata_list = []

        for room_key, description in room_descriptions.items():
            parts = room_key.split("_")
            import clip
            text_tokens = clip.tokenize([description]).to(self.device)
            with __import__("torch").no_grad():
                feat = self.model.encode_text(text_tokens)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            features_list.append(feat.cpu().numpy())
            metadata_list.append({
                "room_type": parts[1] if len(parts) > 1 else room_key,
                "brand": parts[0] if len(parts) > 0 else "华住",
                "image_path": None,
                "description": description
            })

        self.room_features = np.vstack(features_list)
        self.room_metadata = metadata_list
        self._save_db()
        print(f"[CLIP] 文本向量库构建完成，共 {len(metadata_list)} 条")

    def _save_db(self):
        os.makedirs(self.image_db_path, exist_ok=True)
        save_path = os.path.join(self.image_db_path, "clip_db.pkl")
        with open(save_path, "wb") as f:
            pickle.dump({"features": self.room_features, "metadata": self.room_metadata}, f)
        print(f"[CLIP] 向量库已保存: {save_path}")

    def _load_db(self):
        db_path = os.path.join(self.image_db_path, "clip_db.pkl")
        if not os.path.exists(db_path):
            print("[CLIP] 向量库不存在，自动构建文本描述备选库...")
            self._load_model()
            self._build_text_db()
            return
        with open(db_path, "rb") as f:
            data = pickle.load(f)
        self.room_features = data["features"]
        self.room_metadata = data["metadata"]
        print(f"[CLIP] 向量库加载成功，共 {len(self.room_metadata)} 条")

    def search_by_image(
        self,
        image_input,  # PIL.Image, 文件路径, 或numpy array
        top_k: int = 3
    ) -> List[dict]:
        """
        以图搜房主函数
        
        Args:
            image_input: 用户上传的图片
            top_k: 返回最相似房型数量
        
        Returns:
            [{"room_type": ..., "brand": ..., "similarity": ..., "rank": ...}, ...]
        """
        import torch

        self._load_model()
        if self.room_features is None:
            self._load_db()

        # 处理输入图片
        if isinstance(image_input, str):
            img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input).convert("RGB")
        else:
            img = image_input.convert("RGB") if hasattr(image_input, "convert") else image_input

        # 编码查询图片
        img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            query_feat = self.model.encode_image(img_tensor)
            query_feat = query_feat / query_feat.norm(dim=-1, keepdim=True)
        query_vec = query_feat.cpu().numpy()

        # 计算余弦相似度
        similarities = (self.room_features @ query_vec.T).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            meta = self.room_metadata[idx]
            results.append({
                "rank": rank,
                "room_type": meta["room_type"],
                "brand": meta["brand"],
                "similarity": float(similarities[idx]),
                "similarity_pct": f"{float(similarities[idx]) * 100:.1f}%",
                "image_path": meta.get("image_path"),
            })

        return results

    def format_result(self, results: List[dict]) -> str:
        """格式化搜索结果为可读文本"""
        if not results:
            return "未找到相似房型"
        lines = ["根据您上传的图片，为您匹配以下相似房型："]
        for r in results:
            lines.append(
                f"第{r['rank']}名：{r['brand']} {r['room_type']} "
                f"（相似度 {r['similarity_pct']}）"
            )
        return "\n".join(lines)


# ---- 全局单例 ----
_clip_instance = None

def get_clip_searcher(model_name: str = "ViT-B/32", image_db_path: str = "knowledge_base/room_images") -> CLIPRoomSearch:
    global _clip_instance
    if _clip_instance is None:
        _clip_instance = CLIPRoomSearch(model_name=model_name, image_db_path=image_db_path)
    return _clip_instance


if __name__ == "__main__":
    searcher = CLIPRoomSearch()
    searcher.build_image_db()
    print("[CLIP] 以图搜房模块初始化完成")
    print("[CLIP] 使用示例:")
    print("  results = searcher.search_by_image('path/to/your/image.jpg')")
    print("  print(searcher.format_result(results))")
