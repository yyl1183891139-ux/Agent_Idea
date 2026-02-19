import os, json, re, hashlib, requests, time, io
import xml.etree.ElementTree as ET
from typing import Dict, List
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import pypdf


class ArXivAcademicRAGTool:
    def __init__(self, storage_path: str):
        abs_path = os.path.abspath(storage_path)
        self.qclient = QdrantClient(path=abs_path)
        self.collection_name = "academic_chunks"
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

        # 缓存目录初始化
        self.cache_dir = "./pdf_cache"
        os.makedirs(self.cache_dir, exist_ok=True)

        if not self.qclient.collection_exists(self.collection_name):
            self.qclient.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )

    def _download_and_extract_pdf(self, pdf_url: str) -> List[Dict]:
        """下载并解析PDF，增加本地磁盘缓存检查"""
        # 生成基于URL的唯一ID
        url_hash = hashlib.md5(pdf_url.encode()).hexdigest()
        cache_path = os.path.join(self.cache_dir, f"{url_hash}.json")

        # --- 缓存命中检查 ---
        if os.path.exists(cache_path):
            print(f"📦 [Cache Hit] 发现本地缓存，跳过下载: {pdf_url}")
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        # --- 缓存未命中：执行下载 ---
        print(f"🌐 [Cache Miss] 正在从 ArXiv 在线下载 PDF: {pdf_url}")
        try:
            pdf_link = pdf_url.replace("/abs/", "/pdf/") + ".pdf"
            response = requests.get(pdf_link, timeout=25)
            f = io.BytesIO(response.content)
            reader = pypdf.PdfReader(f)

            chunks = []
            # 提取前10页
            for i in range(min(len(reader.pages), 10)):
                text = reader.pages[i].extract_text()
                if not text: continue
                clean_text = text.replace("\n", " ")
                # 800字切片
                for j in range(0, len(clean_text), 800):
                    chunks.append({
                        "content": clean_text[j:j + 800],
                        "page": i + 1
                    })

            # 保存到本地缓存
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False)

            return chunks
        except Exception as e:
            print(f"❌ PDF 处理错误: {e}")
            return []

    def search_and_index(self, query: str, limit: int = 3):
        words = re.findall(r"\w+", query)
        clean_query = "+".join(words[:5])
        url = f"http://export.arxiv.org/api/query?search_query=all:{clean_query}&max_results={limit}"

        try:
            resp = requests.get(url, timeout=15)
            root = ET.fromstring(resp.content)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            for entry in root.findall("atom:entry", ns):
                title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
                link_node = entry.find("atom:link[@rel='alternate']", ns)
                link_url = link_node.attrib['href'] if link_node is not None else "N/A"

                # 调用带有缓存机制的下载函数
                pdf_chunks = self._download_and_extract_pdf(link_url)

                points = []
                for idx, chunk in enumerate(pdf_chunks):
                    # Point ID 也要包含标题，防止不同论文的索引冲突
                    point_id = hashlib.md5(f"{title}_{idx}".encode()).hexdigest()
                    vector = self.encoder.encode(chunk["content"]).tolist()
                    points.append(PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "title": title,
                            "text": chunk["content"],
                            "page": chunk["page"],
                            "link": link_url
                        }
                    ))
                if points:
                    self.qclient.upsert(collection_name=self.collection_name, points=points)
        except Exception as e:
            print(f"[ArXiv Error] {e}")

    def query_points(self, query: str, limit: int = 5) -> List[Dict]:
        vector = self.encoder.encode(query).tolist()
        result = self.qclient.query_points(collection_name=self.collection_name, query=vector, limit=limit)
        return [p.payload for p in result.points]


class AIScientistV4:
    def __init__(self, api_key: str, model_name: str, db_path: str):
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_name
        self.rag_tool = ArXivAcademicRAGTool(storage_path=db_path)

    def _safe_call(self, contents, system_instruction):
        res = self.client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json"
            )
        )
        # 兼容处理：有些模型返回可能带有 Markdown 代码块
        clean_text = re.sub(r'```json\n?|\n?```', '', res.text).strip()
        return json.loads(clean_text)

    def run_step1_generate(self, input_config: Dict, fetch_limit: int = 3, ref_limit: int = 8) -> Dict:
        topic = input_config.get("broad_topic", "Deep Learning")

        # 1. 检索并索引 (带缓存)
        self.rag_tool.search_and_index(topic, limit=fetch_limit)

        # 2. 查询最相关的片段
        knowledge_chunks = self.rag_tool.query_points(topic, limit=ref_limit)

        # 3. 构造 Context
        context_str = ""
        for i, ck in enumerate(knowledge_chunks):
            context_str += f"-- [Source ID: {i}] --\nTitle: {ck['title']}\nContent: {ck['text']}\n\n"

        idea_instruction = f"""
        You are a Research Architect. Use the provided context to build a research idea.
        MANDATORY:
        - Cite Sources using [Source ID: X] in 'gap' and 'innovation' fields.
        - Return JSON with: title, gap, hypothesis, innovation, deliverable, topology, components, success_metric, baselines, and cited_source_ids (list of ints).
        """

        idea = self._safe_call(
            contents=f"Context:\n{context_str}\n\nUser Spec:\n{json.dumps(input_config)}",
            system_instruction=idea_instruction
        )

        # 召回率计算
        cited_ids = idea.get("cited_source_ids", [])
        total_titles = list(set([ck['title'] for ck in knowledge_chunks]))
        cited_titles = list(set([knowledge_chunks[i]['title'] for i in cited_ids if i < len(knowledge_chunks)]))

        idea["recall_metrics"] = {
            "recall_score": len(cited_titles) / len(total_titles) if total_titles else 0,
            "cited_papers": cited_titles,
            "total_papers": total_titles
        }

        # 模拟学术评审评分 (简略版，可根据需要扩展)
        eval_sys = "学术评审。格式：{'scores': {'novelty': 8.0, 'feasibility': 7.5, 'research_value': 9.0, 'writing': 8.5}, 'feedback': '...'}"
        idea["ai_evaluation"] = self._safe_call(json.dumps(idea), eval_sys)

        return idea