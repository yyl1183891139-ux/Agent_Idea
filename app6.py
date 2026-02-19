import streamlit as st
import os, json, datetime, re
from agent_app6 import AIScientistV4
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()
st.set_page_config(page_title="AI Scientist Pro - Full-Text RAG", layout="wide")

# --- 样式美化 ---
st.markdown("""
    <style>
    .cite-tag {
        background-color: #e1f5fe;
        color: #01579b;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.8em;
        font-weight: bold;
        border: 1px solid #01579b;
    }
    </style>
    """, unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ 全文 RAG 配置")
    api_key = st.text_input("Gemini API Key", type="password") or os.getenv("GOOGLE_API_KEY")
    st.divider()

    st.subheader("检索参数")
    fetch_num = st.slider("ArXiv 论文抓取数 (PDF下载较慢)", 1, 1000, 30)
    ref_num = st.slider("注入 AI 的文本片段数", 1, 2000, 100)

    st.divider()
    st.subheader("评分权重")
    w_nov = st.slider("创新性", 0.0, 1.0, 0.4)
    w_fea = st.slider("可行性", 0.0, 1.0, 0.2)
    w_res = st.slider("研究价值", 0.0, 1.0, 0.2)
    w_wri = st.slider("写作质量", 0.0, 1.0, 0.2)

    ai_human_weight = st.slider("AI 评分占比", 0.0, 1.0, 0.4)

if not api_key:
    st.warning("请先在侧边栏配置 API Key")
    st.stop()


# --- 初始化后台引擎 ---
@st.cache_resource
def get_scientist(key):
    # 使用包含全文处理逻辑的新版类
    return AIScientistV4(api_key=key, model_name="gemini-2.5-flash", db_path="./qdrant_fulltext_db")


scientist = get_scientist(api_key)

if "current_idea" not in st.session_state:
    st.session_state.current_idea = None

# --- UI 交互区 ---
st.title("🔬 AI Scientist Pro")
st.caption("基于全文 PDF 解析与 Chunk-level 溯源的学术构思 Agent")

st.header("📥 导入研究配置")
uploaded_json = st.file_uploader("上传您的研究需求 JSON", type=["json"])

if uploaded_json:
    config_data = json.load(uploaded_json)
    if st.button("🚀 开始深度文献分析与构思"):
        with st.spinner("正在从 ArXiv 下载 PDF 并进行全文索引... (这可能需要 1-2 分钟)"):
            try:
                st.session_state.current_idea = scientist.run_step1_generate(config_data, fetch_num, ref_num)
                st.success("构思生成完毕！")
            except Exception as e:
                st.error(f"生成失败: {e}")

# --- 结果展示区 ---
if st.session_state.current_idea:
    idea = st.session_state.current_idea
    eval_res = idea.get("ai_evaluation", {})
    scores = eval_res.get("scores", {})
    metrics = idea.get("recall_metrics", {})  # 我们在逻辑层新增的指标

    st.divider()
    col_l, col_r = st.columns([2, 1])

    with col_l:
        st.header(f"📘 {idea.get('title', '未命名研究')}")


        # 辅助函数：将 [Source ID: X] 渲染为美观的标签
        def format_citations(text):
            return re.sub(
                r"\[Source ID: (\d+)\]",
                r'<span class="cite-tag">Ref \1</span>',
                str(text)
            )


        st.subheader("📍 核心论证")
        st.markdown(f"**研究缺口 (Gap)**: \n{format_citations(idea.get('gap', 'N/A'))}", unsafe_allow_html=True)
        st.markdown(f"**核心假设 (Hypothesis)**: \n{format_citations(idea.get('hypothesis', 'N/A'))}",
                    unsafe_allow_html=True)
        st.markdown(f"**技术创新 (Innovation)**: \n{format_citations(idea.get('innovation', 'N/A'))}",
                    unsafe_allow_html=True)

        st.subheader("🏗️ 模型拓扑")
        st.code(idea.get("topology", "N/A"), language="text")

        with st.expander("🧩 组件明细与交付物"):
            st.write(idea.get("components", []))
            st.write(f"**预期交付物**: {idea.get('deliverable', 'N/A')}")
            st.write(f"**基准实验**: {idea.get('baselines', [])}")

    with col_r:
        # --- 召回率与引用分析 ---
        st.header("📊 检索与利用质量")

        recall_val = metrics.get("recall_score", 0.0)
        st.metric("文献召回率 (Recall)", f"{recall_val * 100:.1f}%")
        st.progress(recall_val)

        tab1, tab2 = st.tabs(["引用明细", "AI 评分"])

        with tab1:
            st.write("**实际参考的论文:**")
            cited_papers = metrics.get("cited_papers", [])
            if not cited_papers:
                st.write("⚠️ AI 未在正文中明确引用文献。")
            else:
                for paper in cited_papers:
                    st.success(f"📖 {paper}")

            st.divider()
            st.write("**检索到但未被采纳:**")
            all_p = set(metrics.get("total_papers", []))
            unused = all_p - set(cited_papers)
            for paper in unused:
                st.write(f"⚪ {paper}")

        with tab2:
            s_vals = [float(scores.get(k, 0)) for k in ["novelty", "feasibility", "research_value", "writing"]]
            # 计算加权分
            total_w = w_nov + w_fea + w_res + w_wri or 1.0
            fw = [w_nov / total_w, w_fea / total_w, w_res / total_w, w_wri / total_w]
            ai_total = sum(s_vals[i] * fw[i] for i in range(4))

            for i, label in enumerate(["创新性", "可行性", "研究价值", "写作质量"]):
                st.write(f"{label}: **{s_vals[i]:.1f}**")

            st.subheader(f"AI 加权总分: {ai_total:.2f}")
            st.write(f"**评审反馈**: {eval_res.get('feedback', '无')}")

        st.divider()
        u_score = st.slider("人工复核打分", 1.0, 10.0, 8.0)
        final = (ai_total * ai_human_weight) + (u_score * (1 - ai_human_weight))
        st.markdown(f"### 🚀 最终合并分数: `{final:.2f}`")

        if st.button("✅ 确认并导出完整报告"):
            save_path = "./output"
            os.makedirs(save_path, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            f_name = f"{save_path}/report_{timestamp}.json"

            report_data = {
                "metadata": {
                    "topic": config_data.get("broad_topic"),
                    "recall": recall_val,
                    "final_score": final
                },
                "idea": idea
            }
            with open(f_name, "w", encoding="utf-8") as f:
                json.dump(report_data, f, indent=4, ensure_ascii=False)
            st.toast(f"报告已存至 {f_name}")

# --- 页脚说明 ---
st.divider()
st.caption("注：全文 RAG 模式下，系统会下载 ArXiv PDF 并提取前 10 页文本进行语义分段索引。")