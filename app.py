import os
from collections import defaultdict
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
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #090D16;
        color: #E6EEF8;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 5.5rem;
    }
    [data-testid="stHeader"] {
        background-color: #090D16 !important;
    }
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stChatInput"] {
        background-color: #090D16 !important;
    }
    [data-testid="stChatInput"] > div {
        background-color: #0E1729 !important;
        border: 1px solid #1E3A8A !important;
        border-radius: 12px !important;
        color: #E6EEF8 !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #E6EEF8 !important;
    }
    .library-banner {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        border: 1px solid #1B3058;
        border-left: 6px solid #1D4ED8;
        background: linear-gradient(120deg, #0B1426 0%, #101E38 65%, #090D16 100%);
        margin-bottom: 1.1rem;
    }
    .library-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F0F6FC;
        margin: 0;
    }
    .library-sub {
        font-size: 0.94rem;
        color: #9BB8DC;
        margin-top: 0.3rem;
    }
    [data-testid="stSidebar"] {
        background-color: #0A1120 !important;
        border-right: 1px solid #162847;
    }
    [data-testid="stSidebar"] * {
        color: #DCE8F7;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #0E1729 !important;
        color: #E6EEF8 !important;
        border-color: #1E3A8A !important;
    }
    [data-testid="stExpander"] summary {
        background-color: #0E1729 !important;
        color: #E6EEF8 !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] details {
        background-color: #0B1322 !important;
        border: 1px solid #192E54 !important;
        border-radius: 10px !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #0E1729;
        border-color: #192E54 !important;
        border-radius: 10px !important;
    }
    [data-testid="stMetric"] {
        background-color: #0E1729;
        border: 1px solid #192E54;
        border-top: 3px solid #1D4ED8;
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #9BB8DC !important;
    }
    [data-testid="stMetricValue"] {
        color: #F0F6FC !important;
    }
    .stButton > button,
    .stDownloadButton > button {
        background-color: #11203B;
        color: #E6EEF8;
        border: 1px solid #1E3A8A;
        border-radius: 8px;
        font-weight: 500;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
        border-color: #2563EB;
    }
    .stTabs [aria-selected="true"] {
        color: #93C5FD !important;
        border-bottom-color: #1D4ED8 !important;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
CATEGORIZED_QUESTIONS = {
    "วิชาการและหลักสูตร": [
        "มีทั้งหมดกี่กลุ่มสาระ",
        "โครงสร้างหลักสูตรและเวลาเรียนเป็นอย่างไร",
        "เกณฑ์การวัดและประเมินผลการเรียนมีอะไรบ้าง",
    ],
    "ระเบียบและสัญลักษณ์": [
        "เพลงมาร์ชประจำโรงเรียน",
        "กฎระเบียบการแต่งกายของนักเรียน",
        "เวลาเข้าเรียนและเลิกเรียน",
    ],
    "ข่าวและขอบเขตข้อมูล": [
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


def load_web_context(
    question: str = "",
    max_per_file: int = 8000,
    max_total: int = 16000,
) -> list[tuple[str, str]]:
    if not os.path.exists(WEB_DOCS_DIR):
        return []

    q_lower = question.lower().strip()
    q_tokens = [tok for tok in q_lower.replace("?", " ").split() if len(tok) >= 2]

    prepared: list[tuple[int, str, str]] = []
    for fname in get_web_files(WEB_DOCS_DIR):
        fpath = os.path.join(WEB_DOCS_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            raw = clean_pdf_text(f.read())
            cleaned = clean_ocr_lines(raw) if "ที่มา: รูปภาพ" in raw else raw
        if not cleaned:
            continue

        haystack = f"{fname.lower()} {cleaned.lower()}"
        score = sum(haystack.count(tok) for tok in q_tokens)
        prepared.append((score, fname, cleaned))

    prepared.sort(key=lambda item: (-item[0], item[1]))

    items: list[tuple[str, str]] = []
    total_used = 0
    for _, fname, cleaned in prepared:
        remaining = max_total - total_used
        if remaining <= 0:
            break
        chunk = cleaned[: min(max_per_file, remaining)]
        items.append((fname, chunk))
        total_used += len(chunk)
    return items


def format_reference_bar(
    cleaned_docs: list[tuple[str, int, str]],
    web_items: list[tuple[str, str]],
) -> str:
    pages_by_file: dict[str, set[int]] = defaultdict(set)
    for text, page_num, source_name in cleaned_docs:
        if text:
            pages_by_file[source_name].add(page_num)

    parts: list[str] = []
    for doc_name in sorted(pages_by_file.keys()):
        sorted_pages = sorted(pages_by_file[doc_name])
        pages_label = ", ".join(str(p) for p in sorted_pages)
        parts.append(f"**{doc_name}** (หน้า {pages_label})")

    if web_items:
        web_names = sorted({fname for fname, _ in web_items if fname})
        if web_names:
            parts.append(f"**ข้อมูลเสริม:** {', '.join(web_names)}")

    if not parts:
        return ""

    return "\n\n---\n**อ้างอิง:** " + " · ".join(parts)


def build_chat_markdown(messages: list[dict]) -> str:
    lines = [
        "# บันทึกการค้นหาจากห้องสมุดออนไลน์โรงเรียนผดุงนารี",
        f"วันที่ส่งออก: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    for msg in messages:
        role_label = "ผู้ใช้" if msg["role"] == "user" else "ผู้ช่วยห้องสมุด"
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
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.35)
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

    web_items = (
        load_web_context(question=question)
        if selected_file == "ทุกเล่มในห้องสมุด"
        else []
    )
    if web_items:
        web_block = "\n\n".join([
            f"[ข้อมูลเสริมจากไฟล์: {fname}]\n{w_text}" for fname, w_text in web_items
        ])
        context_text = f"{context_text}\n\n{web_block}".strip()

    scope_note = (
        "ทุกแหล่งข้อมูลในห้องสมุด (คู่มือ PDF และข้อมูลเสริม)"
        if selected_file == "ทุกเล่มในห้องสมุด"
        else f"เฉพาะไฟล์คู่มือ '{selected_file}' เท่านั้น"
    )

    if not context_text.strip():
        full_response = f"ขออภัย ไม่พบข้อมูลที่เกี่ยวข้องใน{scope_note}ครับ"
        st.markdown(full_response)
        return full_response

    chain = prompt_template | llm | StrOutputParser()
    answer = chain.invoke({
        "context": context_text,
        "question": question,
        "scope_note": scope_note,
    }).strip()

    source_text = format_reference_bar(cleaned_docs, web_items)

    full_response = answer + source_text
    st.markdown(full_response)

    with st.expander("ดูข้อความดิบจากแหล่งอ้างอิง"):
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


def set_selected_file(file_name: str) -> None:
    st.session_state.selected_file = file_name
    st.session_state.file_selector_box = file_name


def sync_from_selectbox() -> None:
    st.session_state.selected_file = st.session_state.file_selector_box


vectorstore, llm = load_rag_components()
pdf_files = get_library_files()
web_files = get_web_files()

prompt = ChatPromptTemplate.from_template("""
คุณคือผู้ช่วยตอบคำถามประจำ "ห้องสมุดออนไลน์โรงเรียนผดุงนารี" ตอบคำถามของนักเรียน ผู้ปกครอง และครูด้วยภาษาไทยที่เป็นธรรมชาติ ลื่นไหล และเป็นกันเอง แต่ยังคงความสุภาพและน่าเชื่อถือ

ขอบเขตการตอบในรอบนี้: {scope_note}

แนวทางการตอบ:
- ตอบโดยอ้างอิงจาก "ข้อมูลอ้างอิง" ด้านล่างนี้เท่านั้น และต้องอยู่ภายใต้ขอบเขตการตอบที่กำหนดไว้
- ห้ามคัดลอกข้อความดิบจากเอกสารหรือไฟล์ OCR มาวางต่อกันทื่อๆ ให้สรุปและเรียบเรียงใหม่เป็นภาษาไทยที่อ่านง่าย เป็นธรรมชาติ เหมือนคนอธิบายให้ฟังจริงๆ
- หากมีตัวเลข เวลา ระเบียบ ชื่อกิจกรรม หรือเงื่อนไขสำคัญ ให้คงความถูกต้องตรงตาม "ข้อมูลอ้างอิง" ห้ามแต่งหรือเติมข้อเท็จจริงขึ้นมาเอง
- ถ้าคำถามสั้นหรือคลุมเครือ ให้จับใจความสำคัญแล้วตอบให้ตรงจุดทันที โดยไม่ต้องเกริ่นยืดเยื้อ
- หากข้อมูลในเอกสารหรือไฟล์ OCR มีตัวอักษรเพี้ยน เว้นวรรคแปลกๆ หรือมาจากตาราง ให้แปลงให้อ่านเข้าใจง่ายในภาษาไทยปกติ
- หากในข้อมูลอ้างอิงไม่มีเรื่องที่ถามจริงๆ ให้แจ้งตรงๆ ว่าไม่พบข้อมูลดังกล่าวในขอบเขตที่เลือก ห้ามนำข้อมูลจากไฟล์อื่นหรือแต่งคำตอบขึ้นมาเอง

ข้อมูลอ้างอิง:
{context}

คำถาม: {question}
คำตอบ:
""")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_file" not in st.session_state:
    st.session_state.selected_file = "ทุกเล่มในห้องสมุด"

file_options = ["ทุกเล่มในห้องสมุด"] + pdf_files
if st.session_state.selected_file not in file_options:
    st.session_state.selected_file = "ทุกเล่มในห้องสมุด"

if "file_selector_box" not in st.session_state:
    st.session_state.file_selector_box = st.session_state.selected_file

with st.sidebar:
    st.header("ตั้งค่าห้องสมุด")
    st.selectbox(
        "ขอบเขตการค้นหา",
        options=file_options,
        key="file_selector_box",
        on_change=sync_from_selectbox,
    )

    with st.expander("ตั้งค่าการค้นหาขั้นสูง"):
        top_k = st.slider("จำนวนส่วนข้อมูลที่ดึง (k)", min_value=4, max_value=15, value=8)

    st.divider()
    if st.session_state.messages:
        st.download_button(
            label="บันทึกประวัติแชท (.md)",
            data=build_chat_markdown(st.session_state.messages),
            file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    if st.button("ล้างประวัติการสนทนา", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    f"""
    <div class="library-banner">
        <div class="library-title">ห้องสมุดออนไลน์โรงเรียนผดุงนารี</div>
        <div class="library-sub">
            ศูนย์รวมคู่มือนักเรียน ระเบียบ หลักสูตร และข้อมูลเสริมของโรงเรียน พร้อมผู้ช่วยค้นหาคำตอบแบบอ้างอิงแหล่งที่มา
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("คู่มือ PDF ในชั้นหนังสือ", f"{len(pdf_files)} เล่ม")
m2.metric("ข้อมูลเสริม / OCR", f"{len(web_files)} ไฟล์")
m3.metric("โหมดการค้นหาปัจจุบัน", st.session_state.selected_file)

st.subheader("ชั้นหนังสือและคลังเอกสาร")
shelf_tab_pdf, shelf_tab_web = st.tabs(["คู่มือหลัก (PDF)", "ข้อมูลเสริมและข่าวประกาศ (.txt)"])

with shelf_tab_pdf:
    if not pdf_files:
        st.info("ยังไม่มีไฟล์ PDF ในโฟลเดอร์ ./docs")
    else:
        cols_per_row = 2
        for start_idx in range(0, len(pdf_files), cols_per_row):
            row_files = pdf_files[start_idx : start_idx + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, fname in zip(cols, row_files):
                with col:
                    with st.container(border=True):
                        is_selected = st.session_state.selected_file == fname
                        badge = " [กำลังโฟกัสเล่มนี้]" if is_selected else ""
                        st.markdown(f"**{fname}**{badge}")
                        fpath = os.path.join(DOCS_DIR, fname)
                        b1, b2 = st.columns(2)
                        with b1:
                            st.button(
                                "ค้นหาเฉพาะเล่มนี้",
                                key=f"focus_{fname}",
                                use_container_width=True,
                                on_click=set_selected_file,
                                args=(fname,),
                            )
                        with b2:
                            with open(fpath, "rb") as pdf_file:
                                st.download_button(
                                    label="ดาวน์โหลดไฟล์",
                                    data=pdf_file.read(),
                                    file_name=fname,
                                    mime="application/pdf",
                                    key=f"main_dl_{fname}",
                                    use_container_width=True,
                                )

        if st.session_state.selected_file != "ทุกเล่มในห้องสมุด":
            st.button(
                "กลับไปค้นหาทุกเล่มในห้องสมุด",
                key="reset_all_files",
                on_click=set_selected_file,
                args=("ทุกเล่มในห้องสมุด",),
            )

with shelf_tab_web:
    if not web_files:
        st.info("ยังไม่มีไฟล์ข้อมูลเสริมในโฟลเดอร์ ./web_docs")
    else:
        for wname in web_files:
            with st.container(border=True):
                st.markdown(f"**`{wname}`**")
                wpath = os.path.join(WEB_DOCS_DIR, wname)
                try:
                    with open(wpath, "r", encoding="utf-8") as wf:
                        preview_txt = clean_pdf_text(wf.read())[:260]
                    if preview_txt:
                        st.caption(preview_txt + ("..." if len(preview_txt) >= 260 else ""))
                except Exception:
                    pass

st.divider()

st.subheader("ผู้ช่วยค้นหาข้อมูลประจำห้องสมุด")

selected_question = None
with st.expander("คำถามแนะนำตามหมวดหมู่", expanded=len(st.session_state.messages) == 0):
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
        with st.spinner("กำลังค้นหาคำตอบจากชั้นหนังสือ..."):
            full_response = generate_response(
                question=user_question,
                vectorstore=vectorstore,
                llm=llm,
                prompt_template=prompt,
                selected_file=st.session_state.selected_file,
                k=top_k,
            )

    st.session_state.messages.append({"role": "assistant", "content": full_response})