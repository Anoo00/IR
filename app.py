import html
import re

import streamlit as st

# الكود الأصلي لازم يكون محفوظ باسم ir_search.py في نفس الفولدر
from ir_search import QUERIES, STEMMERS, STOP, Index, load_docs, normalize

st.set_page_config(page_title="محرك بحث الأحاديث", page_icon="📜", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Reem+Kufi:wght@500;700&family=Tajawal:wght@400;500;700&display=swap');
.stApp{direction:rtl;background:radial-gradient(ellipse at top,#1b3566 0%,#0c1a36 45%,#081127 100%);color:#f3ead2}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1000px}
.stApp p,.stApp label,.stApp input,.stApp button,.stApp td,.stApp th{font-family:'Tajawal',sans-serif}
.hero{text-align:center;margin:0 auto 28px;padding:38px 20px 30px;border:1px solid #d4af61;
 outline:1px solid #d4af6155;outline-offset:7px;border-radius:220px 220px 18px 18px;background:#0a1530aa}
.hero h1{font-family:'Reem Kufi',sans-serif;font-size:clamp(2rem,6vw,3.6rem);color:#e8c878;margin:0;padding:0}
.hero p{color:#cfc6ad;margin:8px 0 0;font-size:1.05rem}
.card{background:linear-gradient(160deg,#fbf5e4,#f1e6c8);color:#1d2338;border-radius:16px;
 padding:20px 26px;margin:16px 0;border:1px solid #d4af61;box-shadow:inset 0 0 0 4px #fbf5e4,inset 0 0 0 5px #d4af6188}
.meta{display:flex;justify-content:space-between;font-family:'Reem Kufi',sans-serif;color:#8a6a1f;margin-bottom:8px}
.hadith{font-family:'Amiri',serif;font-size:1.35rem;line-height:2.2;text-align:justify}
.hadith mark{background:#e8c87877;color:inherit;border-radius:5px;padding:0 3px}
.bar{height:4px;background:#d4af6133;border-radius:4px;margin-top:10px}
.bar i{display:block;height:100%;background:#a8842f;border-radius:4px}
.gold{width:100%;border-collapse:collapse;margin:10px 0 24px;background:#0a1530cc}
.gold th{color:#e8c878;border-bottom:2px solid #d4af61;padding:10px;text-align:right}
.gold td{border-bottom:1px solid #d4af6133;padding:9px 10px;text-align:right}
.stButton button{border:1px solid #d4af6188;border-radius:30px;background:transparent;color:#f3ead2;width:100%}
.stButton button:hover{background:#d4af61;color:#0c1a36;border-color:#d4af61}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="جاري تحميل الأحاديث وبناء الفهارس...")
def build():
    docs = load_docs()
    return docs, {name: Index(docs, name) for name in STEMMERS}


def highlight(text, ix, terms):
    words = []
    for word in text.split():
        parts = re.findall(r"[\u0621-\u064A]+", normalize(word))
        hit = any(p not in STOP and len(p) > 1 and ix.stem(p) in terms for p in parts)
        safe = html.escape(word)
        words.append(f"<mark>{safe}</mark>" if hit else safe)
    return " ".join(words)


def table(headers, rows):
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    st.markdown(f'<table class="gold"><tr>{head}</tr>{body}</table>', unsafe_allow_html=True)


def set_query(value):
    st.session_state["query"] = value


st.markdown(
    '<div class="hero"><h1>محرك بحث الأحاديث</h1>'
    "<p>ابحث في أحاديث من صحيح البخاري وقارن بين طرق استخلاص الجذور</p></div>",
    unsafe_allow_html=True,
)

try:
    docs, indexes = build()
except Exception as error:
    st.error(f"تعذر تحميل البيانات. تأكد من اتصال الإنترنت ثم أعد التشغيل. التفاصيل: {error}")
    st.stop()

LABELS = {"light": "Light10", "isri": "ISRI", "none": "بدون Stemming"}
search_tab, similar_tab, compare_tab = st.tabs(["البحث", "الكلمات المشابهة", "المقارنة"])

with search_tab:
    query = st.text_input("اكتب ما تبحث عنه", key="query", placeholder="مثال: صيام شهر رمضان")
    for col, example in zip(st.columns(3), QUERIES[:3]):
        col.button(example, on_click=set_query, args=(example,))

    c1, c2, c3 = st.columns([2, 2, 1])
    name = c1.radio("طريقة الجذر", list(LABELS), format_func=LABELS.get, horizontal=True)
    mode = c2.radio("نوع البحث", ["ترتيب TF-IDF", "AND", "OR"], horizontal=True)
    limit = c3.selectbox("عدد النتائج", [3, 5, 10, 20], index=1)

    if query.strip():
        ix = indexes[name]
        results = ix.search(query, len(docs))
        if mode != "ترتيب TF-IDF":
            allowed = ix.boolean(query, mode.lower())
            results = [(d, s) for d, s in results if d in allowed]
        if not results:
            st.info("لا توجد نتائج. جرّب كلمات أخرى أو اختر OR.")
        else:
            st.caption(f"{len(results)} نتيجة")
            terms = set(ix.process(query))
            for doc_id, score in results[:limit]:
                st.markdown(
                    f'<div class="card"><div class="meta"><span>حديث رقم {html.escape(doc_id)}</span>'
                    f"<span>درجة التشابه {score:.3f}</span></div>"
                    f'<div class="hadith">{highlight(docs[doc_id], ix, terms)}</div>'
                    f'<div class="bar"><i style="width:{min(score, 1) * 100:.0f}%"></i></div></div>',
                    unsafe_allow_html=True,
                )

with similar_tab:
    word = st.text_input("اكتب كلمة واحدة", placeholder="مثال: الصلاة")
    if word.strip():
        for col, key in zip(st.columns(2), ["light", "isri"]):
            with col:
                st.subheader(LABELS[key])
                found = indexes[key].similar_terms(word)
                if found:
                    table(["الكلمة (بعد المعالجة)", "التشابه"], [(t, f"{s:.3f}") for t, s in found])
                else:
                    st.info("لا توجد كلمات مشابهة لهذه الكلمة.")

with compare_tab:
    st.subheader("حجم الفهرس وزمن البناء")
    table(
        ["الطريقة", "عدد المفردات", "زمن البناء (ثانية)"],
        [(LABELS[n], len(ix.postings), f"{ix.build_time:.2f}") for n, ix in indexes.items()],
    )
    st.subheader("نتائج استعلامات الاختبار")
    rows = []
    for q in QUERIES:
        top = {n: {d for d, _ in ix.search(q)} for n, ix in indexes.items()}
        rows.append(
            [q]
            + [len(indexes[n].boolean(q, "or")) for n in LABELS]
            + [len(top["light"] & top["isri"])]
        )
    table(["الاستعلام"] + [f"نتائج {v}" for v in LABELS.values()] + ["المشترك في أول 10"], rows)
