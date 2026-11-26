import streamlit as st
from zai import ZhipuAiClient
import json

# ================= 1. 页面基础设置 =================
st.set_page_config(page_title="岗位匹配判断器", page_icon="🎯", layout="wide")
st.title("🎯 岗位匹配判断器 (V1 基础版)")
st.caption("评测驱动的 AI 产品原型 | 基于智谱 GLM-4-Flash")

# ================= 2. 侧边栏：API Key 和 Prompt 版本选择 =================
with st.sidebar:
    st.header("⚙️ 配置面板")
    api_key = st.text_input("请输入你的智谱 API Key", type="password", help="在 open.bigmodel.cn 控制台获取")
    
    prompt_version = st.radio(
        "选择 Prompt 版本 (用于对照评测)",
        ("v1-基础判断", "v2-加入硬性门槛"),
        captions=["仅做语义匹配判断", "前置硬性规则（年限/学历）兜底"]
    )

# ================= 3. 定义不同版本的 Prompt =================
def get_prompt(version, resume, jd):
    if version == "v1-基础判断":
        system_prompt = "你是一个求职匹配判断器。请根据简历和JD进行匹配分析。"
        user_prompt = f"""
        简历：{resume}
        岗位JD：{jd}
        请只输出 JSON 格式结果，不要包含其他任何文字：
        {{"label": "强匹配/边缘/不匹配", "reasons": ["理由1", "理由2"], "gaps": ["缺口1", "缺口2"]}}
        """
    else:
        system_prompt = """你是一个严谨的求职匹配判断器。
        硬性规则（不满足任一条，最高只能判为“边缘”或“不匹配”）：
        1. 工作年限低于JD最低要求。
        2. 学历层次低于JD硬性要求。
        3. 岗位明确要求“非外包”，而简历当前为外包经历。
        只使用简历中实际出现的信息，不要推测或编造。"""
        user_prompt = f"""
        简历：{resume}
        岗位JD：{jd}
        请基于硬性规则优先的原则，只输出 JSON 格式结果：
        {{"label": "强匹配/边缘/不匹配", "reasons": ["理由1", "理由2"], "gaps": ["缺口1", "缺口2"]}}
        """
    return system_prompt, user_prompt

# ================= 4. 页面主体：输入区 =================
col1, col2 = st.columns(2)
with col1:
    st.subheader("📄 你的简历")
    resume_text = st.text_area("粘贴简历文本", height=300, placeholder="例如：22年软件经验，主导过...")

with col2:
    st.subheader("🏢 目标岗位 JD")
    jd_text = st.text_area("粘贴岗位 JD 文本", height=300, placeholder="例如：负责教育平台重构，要求3年以上产品经验...")

# ================= 5. 核心逻辑：调用模型并输出 =================
if st.button("🚀 开始判断匹配度", type="primary"):
    if not api_key:
        st.error("请先在左侧侧边栏输入智谱 API Key！")
    elif not resume_text or not jd_text:
        st.warning("请确保简历和 JD 文本都已填写。")
    else:
        with st.spinner(f"正在调用 GLM-4-Flash 进行 [{prompt_version}] 分析..."):
            try:
                # 这里改成了 ZhipuClient
                client = ZhipuAiClient(api_key=api_key)
                sys_prompt, usr_prompt = get_prompt(prompt_version, resume_text, jd_text)
                
                # 发起请求
                response = client.chat.completions.create(
                    model="glm-4-flash",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": usr_prompt}
                    ],
                    temperature=0.1,
                )
                
                result_text = response.choices[0].message.content
                st.success("分析完成！")
                
                clean_json = result_text.replace("```json", "").replace("```", "").strip()
                data = json.loads(clean_json)
                
                st.subheader(f"匹配结果：{data.get('label', '未知')}")
                c1, c2 = st.columns(2)
                with c1:
                    st.info("✅ 匹配理由")
                    for r in data.get("reasons", []):
                        st.write(f"- {r}")
                with c2:
                    st.error("⚠️ 能力缺口")
                    for g in data.get("gaps", []):
                        st.write(f"- {g}")
                        
                with st.expander("查看模型原始输出 (Raw JSON)"):
                    st.code(result_text, language="json")

            except Exception as e:
                st.error(f"调用失败，请检查 API Key 或网络。错误信息：{e}")