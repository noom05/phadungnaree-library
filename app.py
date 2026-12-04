import os
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

DOCS_DIR = "./docs"
WEB_DOCS_DIR = "./web_docs"

st.set_page_config(
    page_title="ห้องสมุดออนไลน์โรงเรียนผดุงนารี",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 5rem;
    }
    .hero-banner {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border: 1px solid rgba(150, 160, 180, 0.25);
        background: rgba(150, 160, 180, 0.06);
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CATEGORIZED_QUESTIONS = {
    "📖 วิชาการและหลักสูตร": [
        "มีทั้งหมดกี่กลุ่มสาระ",
        "โครงสร้างหลักสูตรและเวลาเรียนเป็นอย่างไร",
        "เกณฑ์การวัดและประเมินผลการเรียนมีอะไรบ้าง",
    ],
    "🏫 ระเบียบและสัญลักษณ์": [
        "เพลงมาร์ชประจำโรงเรียน",
        "กฎระเบียบการแต่งกายของนักเรียน",
        "เวลาเข้าเรียนและเลิกเรียน",
    ],
    "🔎 ข่าวและขอบเขตข้อมูล": [
        "งานประกวดโปงลาง",
        
    ],
}


def clean_pdf_text(text: str) -> str:
    return text.replace("\ufffd", "").strip()


def clean_ocr_lines(text: str) -> str:
    good_lines = []
    for line in text.splitlines():
        s = line.strip()
        if len(s) >= 4 and not s.startswith("ที่มา:"):
            good_lines.append(s)
    return "\n".join(good_lines)


def get_library_files(docs_dir: str = DOCS_DIR) -> list[str]:
    if not os.path.exists(docs_dir):
        return []
    return sorted([f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")])


def get_web_files(web_dir: str = WEB_DOCS_DIR) -> list[str]:
    if not os.path.exists(web_dir):
        return []
    return sorted([f for f in os.listdir(web_dir) if f.lower().endswith(".txt")])


def load_web_context(max_per_file: int = 8000, max_total: int = 16000) -> list[tuple[str, str]]:
    if not os.path.exists(WEB_DOCS_DIR):
        return []
    items = []
    total_used = 0
    for fname in get_web_files(WEB_DOCS_DIR):
        fpath = os.path.join(WEB_DOCS_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            raw = clean_pdf_text(f.read())
            cleaned = clean_ocr_lines(raw) if "ที่มา: รูปภาพ" in raw else raw
        if not cleaned:
            continue
        remaining = max_total - total_used
        if remaining <= 0:
            break
        chunk = cleaned[: min(max_per_file, remaining)]
        items.append((fname, chunk))
        total_used += len(chunk)
    return items


def build_chat_markdown(messages: list[dict]) -> str:
    lines = [
        "# บันทึกการค้นหาจากห้องสมุดออนไลน์โรงเรียนผดุงนารี",
        f"วันที่ส่งออก: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    for msg in messages:
        role_label = "👤 ผู้ใช้" if msg["role"] == "user" else "🤖 บรรณารักษ์ AI"
        lines.append(f"### {role_label}")
        lines.append(msg["content"])
        lines.append("")
    return "\n".join(lines)


@st.cache_resource
def load_rag_components():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
    )
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    return vectorstore, llm


def retrieve_library_docs(vectorstore: Chroma, question: str, selected_file: str, k: int = 8):
    if selected_file != "ทุกเล่มในห้องสมุด":
        docs = vectorstore.as_retriever(search_kwargs={"k": max(k * 2, 12)}).invoke(question)
        filtered = [
            doc
            for doc in docs
            if os.path.basename(doc.metadata.get("source", "")) == selected_file
        ]
        return filtered[:k]

    return vectorstore.as_retriever(search_kwargs={"k": k}).invoke(question)


def generate_response(
    question: str,
    vectorstore: Chroma,
    llm: ChatGoogleGenerativeAI,
    prompt_template: ChatPromptTemplate,
    selected_file: str,
    k: int,
) -> str:
    retrieved_docs = retrieve_library_docs(vectorstore, question, selected_file, k=k)
    cleaned_docs = [
        (
            clean_pdf_text(doc.page_content),
            int(doc.metadata.get("page", 0)) + 1,
            os.path.basename(doc.metadata.get("source", "คู่มือโรงเรียน.pdf")),
        )
        for doc in retrieved_docs
    ]

    context_text = "\n\n".join([
        f"[{source_name} | หน้า {page_num}]\n{text}"
        for text, page_num, source_name in cleaned_docs
        if text
    ])

    web_items = load_web_context()
    if web_items:
        web_block = "\n\n".join([
            f"[ข้อมูลเสริมจากไฟล์: {fname}]\n{w_text}" for fname, w_text in web_items
        ])
        context_text = f"{context_text}\n\n{web_block}".strip()

    chain = prompt_template | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question}).strip()

    source_pairs = sorted({
        (source_name, page_num) for text, page_num, source_name in cleaned_docs if text
    })
    pdf_refs = [f"{name} หน้า {page}" for name, page in source_pairs]
    web_refs = [f"ไฟล์เสริม {fname}" for fname, _ in web_items]
    all_refs = pdf_refs + web_refs
    source_text = f"\n\n---\n📄 **อ้างอิง:** {', '.join(all_refs)}" if all_refs else ""

    full_response = answer + source_text
    st.markdown(full_response)

    with st.expander("🔍 ดูข้อความดิบจากคู่มือและไฟล์เสริม"):
        if not cleaned_docs and not web_items:
            st.warning("ไม่พบข้อมูลที่ดึงออกมาจากฐานข้อมูล")
        else:
            for i, (text, page_num, source_name) in enumerate(cleaned_docs):
                st.markdown(f"**ชิ้นที่ {i + 1} — {source_name} (หน้า {page_num}):**")
                st.text(text if text else "[หน้านี้ไม่มีข้อความในชั้น PDF]")
            for fname, w_text in web_items:
                st.markdown(f"**ข้อมูลเสริม — {fname}:**")
                st.text(w_text)

    return full_response


vectorstore, llm = load_rag_components()
pdf_files = get_library_files()
web_files = get_web_files()

prompt = ChatPromptTemplate.from_template("""
คุณคือผู้ช่วยตอบคำถามของโรงเรียนผดุงนารี จงตอบให้ตรงคำถาม กระชับ และชัดเจน โดยอ้างอิงจาก "ข้อมูลอ้างอิง" ด้านล่างนี้เท่านั้น (รวมทั้งคู่มือ PDF และข้อมูลเสริมจากไฟล์ข้อความ/OCR)
- หากคำถามสั้นหรือใช้คำย่อ/คำไม่ครบ ให้แยกคำสำคัญในคำถาม (เช่น โปงลาง, ประกวด, 100 ปี) แล้วค้นหาเนื้อหาที่เกี่ยวข้องในข้อมูลอ้างอิงทั้งหมดก่อนตอบ
- ตอบเข้าประเด็นทันที ไม่ต้องเกริ่นยืดเยื้อ หากมีหลายประเด็นให้จัดเป็นหัวข้อหรือ bullet สั้นๆ
- ข้อมูลจากไฟล์เสริมอาจมาจากการอ่านรูปภาพ (OCR) จึงอาจมีตัวอักษรหรือวรรคตอนเพี้ยนบ้าง ให้จับใจความสำคัญและเรียบเรียงเป็นภาษาไทยที่อ่านเข้าใจง่าย โดยห้ามแต่งข้อมูลที่ไม่มีในบริบท
- หากในข้อมูลอ้างอิงมีเนื้อหาที่ตรงกับคำถาม แต่ตัวอักษร/สระ/วรรณยุกต์ใน PDF เพี้ยนหรือมีสัญลักษณ์คั่น ให้เรียบเรียงเป็นคำภาษาไทยที่ถูกต้องตามบริบทโดยห้ามแต่งเนื้อเพลงหรือเพิ่มข้อมูลเอง
- เฉพาะกรณีที่ไม่มีข้อมูลเกี่ยวข้องเลยจริงๆ จึงตอบว่า "ขออภัย ไม่พบข้อมูลดังกล่าวในคลังข้อมูลของโรงเรียนครับ"

ข้อมูลอ้างอิง:
{context}

คำถาม: {question}
คำตอบ:
""")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("🏛️ คลังเอกสาร")
    selected_file = st.selectbox(
        "ขอบเขตการค้นหา",
        options=["ทุกเล่มในห้องสมุด"] + pdf_files,
    )

    st.subheader("📖 คู่มือ PDF")
    if not pdf_files:
        st.info("ยังไม่มีไฟล์ PDF ในโฟลเดอร์ ./docs")
    else:
        for fname in pdf_files:
            fpath = os.path.join(DOCS_DIR, fname)
            st.markdown(f"- **{fname}**")
            with open(fpath, "rb") as pdf_file:
                st.download_button(
                    label=f"⬇️ ดาวน์โหลด {fname}",
                    data=pdf_file.read(),
                    file_name=fname,
                    mime="application/pdf",
                    key=f"dl_{fname}",
                    use_container_width=True,
                )

    with st.expander("🌐 ข้อมูลเสริมที่เชื่อมต่อ"):
        if not web_files:
            st.caption("ยังไม่มีไฟล์เสริมใน ./web_docs")
        else:
            st.caption(f"โหลดแล้ว {len(web_files)} ไฟล์จาก ./web_docs")
            for wname in web_files:
                st.markdown(f"- `{wname}`")

    with st.expander("⚙️ ตั้งค่าการค้นหาขั้นสูง"):
        top_k = st.slider("จำนวนส่วนข้อมูลที่ดึง (k)", min_value=4, max_value=15, value=8)

    st.divider()
    if st.session_state.messages:
        st.download_button(
            label="💾 บันทึกประวัติแชท (.md)",
            data=build_chat_markdown(st.session_state.messages),
            file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    if st.button("🗑️ ล้างประวัติการสนทนา", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">📚 ห้องสมุดออนไลน์โรงเรียนผดุงนารี</div>
        <div class="hero-sub">
            ค้นหาข้อมูลจากคู่มือโรงเรียน ({len(pdf_files)} เล่ม) และข่าวประกาศเสริม ({len(web_files)} ไฟล์) พร้อมแหล่งอ้างอิง
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_question = None
with st.expander("💡 คำถามแนะนำตามหมวดหมู่", expanded=len(st.session_state.messages) == 0):
    tab_labels = list(CATEGORIZED_QUESTIONS.keys())
    tabs = st.tabs(tab_labels)
    for tab, cat_name in zip(tabs, tab_labels):
        with tab:
            q_list = CATEGORIZED_QUESTIONS[cat_name]
            cols = st.columns(3)
            for idx, q in enumerate(q_list):
                with cols[idx % 3]:
                    if st.button(q, key=f"sug_{cat_name}_{idx}", use_container_width=True):
                        selected_question = q

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed_question = st.chat_input("พิมพ์คำถามเกี่ยวกับระเบียบ หลักสูตร หรือข้อมูลโรงเรียน...")
user_question = selected_question or typed_question

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("กำลังค้นหาคำตอบ..."):
            full_response = generate_response(
                question=user_question,
                vectorstore=vectorstore,
                llm=llm,
                prompt_template=prompt,
                selected_file=selected_file,
                k=top_k,
            )

    st.session_state.messages.append({"role": "assistant", "content": full_response})