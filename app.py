import os, re, io, json, hashlib
from typing import List, Dict
import streamlit as st

st.set_page_config(page_title="SourceWise — AI Notebook", page_icon="📚", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
:root { --ink:#172033; --muted:#64748b; --line:#e7eaf0; --panel:#fbfcfe; }
.block-container { padding-top: 1.2rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #f7f8fb; border-right: 1px solid #e7eaf0; }
.hero { padding: 1.25rem 1.5rem; border:1px solid var(--line); border-radius:18px;
        background:linear-gradient(115deg,#f7f9ff,#f8fbfa); margin-bottom:1rem; }
.hero h1 { margin:0; color:#172033; font-size:2rem; }
.hero p { color:#64748b; margin:.35rem 0 0 0; }
.panel { border:1px solid #e7eaf0; border-radius:14px; padding:1rem; background:white; }
.smallmuted { color:#64748b; font-size:.88rem; }
.sourcepill { display:inline-block; background:#eef2ff; color:#3949ab; padding:3px 8px;
              border-radius:20px; font-size:.78rem; margin:2px; }
div.stButton > button { border-radius:10px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>📚 SourceWise</h1>
  <p>Your personal AI research and study notebook. Add sources, ask questions, and turn your material into useful study tools.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Session state ----------
for key, default in {
    "sources": [], "messages": [], "studio": {}, "notes": ""
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Text extraction ----------
def clean_text(s: str) -> str:
    s = s.replace("\\x00", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def extract_upload(uploaded):
    name = uploaded.name
    data = uploaded.getvalue()
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    text = ""
    if ext == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception as e:
            raise ValueError(f"Could not read PDF: {e}")
    elif ext in ("txt", "md", "csv", "json", "html"):
        text = data.decode("utf-8", errors="ignore")
        if ext == "html":
            from bs4 import BeautifulSoup
            text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    elif ext == "docx":
        from docx import Document
        doc = Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
        for table in doc.tables:
            for row in table.rows:
                text += "\n" + " | ".join(c.text for c in row.cells)
    else:
        raise ValueError("Supported uploads: PDF, DOCX, TXT, MD, CSV, JSON, HTML.")
    return clean_text(text)

def add_source(name, text, origin="Upload"):
    text = clean_text(text)
    if not text:
        return False
    digest = hashlib.sha1((name + text[:500]).encode()).hexdigest()
    if any(s["id"] == digest for s in st.session_state.sources):
        return False
    st.session_state.sources.append({"id": digest, "name": name, "text": text,
                                     "origin": origin, "chars": len(text)})
    return True

def chunk_text(text, size=1100, overlap=150):
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        end = min(len(words), start + size // 6)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(start + 1, end - overlap // 6)
    return chunks

def all_chunks():
    out = []
    for src in st.session_state.sources:
        for i, chunk in enumerate(chunk_text(src["text"])):
            out.append({"source": src["name"], "chunk": i + 1, "text": chunk})
    return out

def retrieve(query, top_k=6):
    chunks = all_chunks()
    terms = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower()))
    scored = []
    for c in chunks:
        words = re.findall(r"\b[a-zA-Z0-9]{3,}\b", c["text"].lower())
        if not words:
            continue
        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        score = sum((1 + counts.get(t, 0)) for t in terms if t in counts)
        if score:
            scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:top_k]]

def groq_client():
    key = st.session_state.get("groq_key") or os.getenv("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
        return Groq(api_key=key)
    except Exception:
        return None

def ai_text(prompt, system="You are a careful research assistant. Use only the supplied source excerpts. If the answer is not in them, say so."):
    client = groq_client()
    if client:
        model = st.session_state.get("model", "llama-3.3-70b-versatile")
        try:
            res = client.chat.completions.create(
                model=model, temperature=0.25, max_tokens=1800,
                messages=[{"role":"system","content":system},
                          {"role":"user","content":prompt}]
            )
            return res.choices[0].message.content
        except Exception as e:
            st.warning(f"Groq request failed; using local fallback. ({e})")
    return None

def source_context(chunks):
    return "\n\n".join(
        f"[{c['source']} · excerpt {c['chunk']}]\n{c['text']}" for c in chunks
    )

def fallback_answer(query, chunks):
    if not chunks:
        return "I couldn't find a relevant passage in the sources. Try adding a source or asking a more specific question."
    lines = []
    for c in chunks[:4]:
        sentences = re.split(r"(?<=[.!?])\s+", c["text"])
        lines.append(" ".join(sentences[:3]))
    return "Here are the most relevant passages I found:\n\n" + "\n\n".join(
        f"• {line} **[{chunks[i]['source']} · excerpt {chunks[i]['chunk']}]**"
        for i, line in enumerate(lines)
    )

# ---------- Sidebar: sources ----------
with st.sidebar:
    st.markdown("## Sources")
    st.caption("Add material to ground your notebook.")
    uploads = st.file_uploader(
        "Upload documents", type=["pdf","docx","txt","md","csv","json","html"],
        accept_multiple_files=True
    )
    if uploads:
        for f in uploads:
            try:
                if add_source(f.name, extract_upload(f)):
                    st.success(f"Added {f.name}")
            except Exception as e:
                st.error(f"{f.name}: {e}")
    with st.expander("Add a website"):
        url = st.text_input("Web page URL", placeholder="https://example.com/article")
        if st.button("Import webpage", use_container_width=True):
            if url:
                try:
                    import requests
                    from bs4 import BeautifulSoup
                    r = requests.get(url, timeout=20, headers={"User-Agent":"Mozilla/5.0"})
                    r.raise_for_status()
                    soup = BeautifulSoup(r.text, "html.parser")
                    for tag in soup(["script","style","nav","footer","header"]):
                        tag.decompose()
                    title = soup.title.get_text(" ", strip=True) if soup.title else url
                    body = soup.get_text(" ", strip=True)
                    if add_source(title, body, "Web"):
                        st.success("Webpage added.")
                    else:
                        st.info("This source is already in the notebook.")
                except Exception as e:
                    st.error(f"Could not import page: {e}")
    with st.expander("Paste text"):
        pasted_name = st.text_input("Source title", value="Pasted notes")
        pasted_text = st.text_area("Paste your notes or transcript", height=130)
        if st.button("Add pasted source", use_container_width=True):
            if pasted_text.strip():
                add_source(pasted_name, pasted_text, "Pasted")
                st.success("Text source added.")
    st.divider()
    st.markdown(f"**Notebook sources · {len(st.session_state.sources)}**")
    if st.session_state.sources:
        for idx, src in enumerate(st.session_state.sources):
            a, b = st.columns([5,1])
            a.markdown(f"**{src['name']}**")
            a.caption(f"{src['origin']} · {src['chars']:,} characters")
            if b.button("✕", key=f"remove_{src['id']}", help="Remove source"):
                st.session_state.sources.pop(idx)
                st.rerun()
        if st.button("Clear all sources", use_container_width=True):
            st.session_state.sources = []
            st.session_state.messages = []
            st.session_state.studio = {}
            st.rerun()
    else:
        st.info("No sources yet. Upload a PDF or paste notes to get started.")
    st.divider()
    st.markdown("### AI settings")
    st.session_state.groq_key = st.text_input(
        "Groq API key", type="password",
        value=st.session_state.get("groq_key", ""),
        help="Optional. Stored only in this running session. You can also set GROQ_API_KEY as an environment variable."
    )
    st.session_state.model = st.selectbox(
        "Model", ["llama-3.3-70b-versatile","llama-3.1-8b-instant","openai/gpt-oss-120b"],
        index=0
    )
    st.caption("Without a key, retrieval and basic study tools still work using local text processing.")

# ---------- Main workspace ----------
if not st.session_state.sources:
    st.info("👈 Add one or more sources in the left panel to begin.")
    st.markdown("### What you can do")
    c1,c2,c3 = st.columns(3)
    c1.markdown("**💬 Ask questions**\n\nGet answers grounded in your uploaded material, with source references.")
    c2.markdown("**🧠 Understand**\n\nCreate summaries, study guides, and mind-map outlines.")
    c3.markdown("**🎓 Practice**\n\nGenerate flashcards and quizzes from your own notes.")
else:
    tabs = st.tabs(["💬 Chat", "✨ Studio", "📝 Notes"])
    with tabs[0]:
        left, right = st.columns([3,1])
        with left:
            st.subheader("Chat with your sources")
            st.caption("Answers are grounded in retrieved excerpts. Check the source references.")
        with right:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        question = st.chat_input("Ask a question about your sources…")
        if question:
            st.session_state.messages.append({"role":"user","content":question})
            chunks = retrieve(question, 7)
            ctx = source_context(chunks)
            prompt = f"""Answer the question using ONLY the source excerpts below.
Cite claims inline using the exact source labels in square brackets, for example [lecture.pdf · excerpt 2].
If the sources do not contain the answer, say that clearly. Do not invent facts.

QUESTION: {question}

SOURCE EXCERPTS:
{ctx}"""
            answer = ai_text(prompt)
            if not answer:
                answer = fallback_answer(question, chunks)
            st.session_state.messages.append({"role":"assistant","content":answer})
            st.rerun()
        with st.expander("View indexed source excerpts"):
            q = st.text_input("Find passages", key="passage_search")
            if q:
                for c in retrieve(q, 8):
                    st.markdown(f"**{c['source']} · excerpt {c['chunk']}**")
                    st.write(c["text"][:1100] + ("…" if len(c["text"])>1100 else ""))
                    st.divider()

    with tabs[1]:
        st.subheader("Studio")
        st.caption("Create useful learning materials from the sources in this notebook.")
        kinds = [
            ("📄","Source summary","A clear overview of the key ideas and important details."),
            ("📘","Study guide","Organized sections, key terms, and review questions."),
            ("🧠","Mind map","A hierarchical outline of the main topics and connections."),
            ("🗂️","Flashcards","Question-and-answer cards for active recall."),
            ("❓","Quiz","Multiple-choice questions with correct answers and explanations."),
            ("📝","Briefing report","A concise report with findings, themes, and takeaways."),
            ("🎙️","Audio overview script","A conversational two-host script suitable for reading aloud."),
        ]
        cols = st.columns(3)
        for i,(emoji,label,desc) in enumerate(kinds):
            with cols[i%3]:
                with st.container(border=True):
                    st.markdown(f"### {emoji} {label}")
                    st.caption(desc)
                    if st.button(f"Generate {label}", key=f"gen_{label}", use_container_width=True):
                        query_map = {
                            "Source summary":"Summarize the important ideas, facts, and conclusions.",
                            "Study guide":"Create a study guide with headings, key terms, and review questions.",
                            "Mind map":"Create a hierarchical mind map outline showing main topics and relationships.",
                            "Flashcards":"Create 12 useful flashcards as Question: / Answer: pairs.",
                            "Quiz":"Create 8 multiple-choice questions with four options, answer, and short explanation.",
                            "Briefing report":"Write a structured briefing report with executive summary, findings, and takeaways.",
                            "Audio overview script":"Write a lively but accurate two-host audio overview conversation based on the sources."
                        }
                        chunks = retrieve(query_map[label], 12)
                        ctx = source_context(chunks)
                        prompt = f"""Create the requested artifact using only these source excerpts. Include source labels beside relevant claims. If information is missing, do not invent it.

TASK: {query_map[label]}

SOURCE EXCERPTS:
{ctx}"""
                        generated = ai_text(prompt, system="You are an expert educator and research assistant. Stay faithful to source material. Make outputs clear, organized, and useful.")
                        if not generated:
                            if label == "Mind map":
                                generated = "# Mind map outline\n\n" + "\n".join(
                                    f"- **{c['source']}**\n  - {c['text'][:260]}…" for c in chunks[:8]
                                )
                            elif label == "Source summary":
                                generated = "\n\n".join(f"**{c['source']}**\n{c['text'][:700]}…" for c in chunks[:5])
                            else:
                                generated = "Add a Groq API key in the sidebar to generate this artifact with an AI model. The relevant source excerpts are shown below.\n\n" + ctx[:9000]
                        st.session_state.studio[label] = generated
                        st.rerun()
        if st.session_state.studio:
            st.divider()
            st.markdown("### Your generated materials")
            for label, content in reversed(list(st.session_state.studio.items())):
                with st.expander(label, expanded=True):
                    st.markdown(content)
                    st.download_button(
                        f"Download {label}",
                        data=content.encode("utf-8"),
                        file_name=re.sub(r"[^a-z0-9]+","_",label.lower()).strip("_")+".md",
                        mime="text/markdown",
                        key=f"download_{label}"
                    )
    with tabs[2]:
        st.subheader("Notebook notes")
        st.caption("Write and keep your own notes alongside your source material during this session.")
        st.session_state.notes = st.text_area(
            "Your notes", value=st.session_state.notes, height=350,
            placeholder="Capture important ideas, questions, and your own thoughts…"
        )
        st.download_button("Download notes", st.session_state.notes,
                           file_name="sourcewise_notes.txt", mime="text/plain")

st.divider()
st.caption("SourceWise is an independent learning project inspired by source-grounded notebook tools. It is not affiliated with Google. Always verify AI-generated content against the original sources.")
              
