import csv, json, math, os, re, time, urllib.request
from collections import Counter, defaultdict
from nltk.stem.isri import ISRIStemmer

URL = "https://raw.githubusercontent.com/fawazahmed0/hadith-api/1/editions/{}.json"
N_EACH = 1000  # 1000 مشكّل + 1000 غير مشكّل

# ---------- 1) البيانات ----------
def download(name):
    path = name + ".json"
    if not os.path.exists(path):
        print("جاري تحميل", name, "...")
        urllib.request.urlretrieve(URL.format(name), path)
    with open(path, encoding="utf-8") as f:
        return [h for h in json.load(f)["hadiths"] if h["text"].strip()]

def load_docs():
    vocalized = download("ara-bukhari")[:N_EACH]
    plain = download("ara-bukhari1")[N_EACH:2 * N_EACH]
    return {str(h["hadithnumber"]): h["text"] for h in vocalized + plain}

# ---------- 2) التطبيع والتقطيع وكلمات التوقف ----------
def normalize(text):
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", text)  # التشكيل والتطويل
    text = re.sub("[أإآٱ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")

STOP = set(normalize(
    "من في على الى إلى عن أن ان إن أنه انه قال قالت يقول ثم لا ما لم لن قد و أو يا هو هي هم "
    "هذا هذه ذلك الذي التي الذين كان كانت إذا اذا حتى مع كل بن ابن أبو أبي ابا عبد حدثنا حدثني "
    "أخبرنا أخبرني سمعت رضي الله عنه عنها عنهما صلى عليه وسلم رسول النبي به له لها فيه منه "
    "فقال وقال فلما أما إلا يا أي كما بعد قبل عند").split())

def tokenize(text):
    return [t for t in re.findall(r"[\u0621-\u064A]+", normalize(text))
            if t not in STOP and len(t) > 1]

# ---------- 3) الـ Stemmers ----------
def light_stem(w):
    """Light10: يشيل السوابق واللواحق الشائعة بس."""
    if len(w) > 3 and w.startswith("و"):
        w = w[1:]
    for p in ("وال", "بال", "كال", "فال", "ال", "لل"):
        if w.startswith(p) and len(w) - len(p) >= 2:
            w = w[len(p):]
            break
    for s in ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي"):
        if w.endswith(s) and len(w) - len(s) >= 2:
            w = w[:-len(s)]
    return w

_isri = ISRIStemmer()
STEMMERS = {"none": lambda w: w, "light": light_stem, "isri": _isri.stem}

# ---------- 4) الفهرس المعكوس + TF-IDF + Cosine ----------
class Index:
    def __init__(self, docs, stemmer):
        start = time.time()
        self.stem = STEMMERS[stemmer]
        self.postings = defaultdict(dict)      # term -> {doc: count}
        for doc_id, text in docs.items():
            tokens = self.process(text)
            for term, count in Counter(tokens).items():
                self.postings[term][doc_id] = count / len(tokens)   # TF
        N = len(docs)
        self.idf = {t: math.log10(N / len(p)) for t, p in self.postings.items()}
        squares = defaultdict(float)
        for t, p in self.postings.items():
            for d, tf in p.items():
                squares[d] += (tf * self.idf[t]) ** 2
        self.norm = {d: math.sqrt(v) for d, v in squares.items()}
        self.build_time = time.time() - start

    def process(self, text):
        return [self.stem(t) for t in tokenize(text)]

    def boolean(self, query, mode="and"):
        sets = [set(self.postings.get(t, {})) for t in self.process(query)]
        if not sets:
            return set()
        return set.intersection(*sets) if mode == "and" else set.union(*sets)

    def search(self, query, k=10):
        tokens = self.process(query)
        q = {t: c / len(tokens) * self.idf[t]
             for t, c in Counter(tokens).items() if t in self.idf}
        q_norm = math.sqrt(sum(v * v for v in q.values()))
        if not q_norm:
            return []
        dot = defaultdict(float)
        for t, wq in q.items():
            for d, tf in self.postings[t].items():
                dot[d] += wq * tf * self.idf[t]
        scores = {d: v / (q_norm * self.norm[d]) for d, v in dot.items()}
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    def similar_terms(self, word, k=8):
        """Term similarity: الـ cosine بين متجهات الكلمات على المستندات."""
        terms = self.process(word)
        if not terms or terms[0] not in self.postings:
            return []
        target = self.postings[terms[0]]
        length = lambda p: math.sqrt(sum(v * v for v in p.values()))
        out = []
        for t, p in self.postings.items():
            common = target.keys() & p.keys()
            if t != terms[0] and len(common) >= 3:
                out.append((t, sum(target[d] * p[d] for d in common) / (length(target) * length(p))))
        return sorted(out, key=lambda x: -x[1])[:k]

# ---------- 5) المقارنة ----------
QUERIES = ["النية في الأعمال", "فضل الصلاة في الجماعة", "صيام شهر رمضان",
           "الصدقة على الفقراء", "بر الوالدين", "طلب العلم"]

def compare(indexes):
    print(f"\n{'Stemmer':8}{'Vocabulary':>12}{'Build(s)':>10}")
    for name, ix in indexes.items():
        print(f"{name:8}{len(ix.postings):>12}{ix.build_time:>10.2f}")
    rows = []
    for q in QUERIES:
        row = {"query": q}
        top = {}
        for name, ix in indexes.items():
            row[name + "_matches"] = len(ix.boolean(q, "or"))
            top[name] = {d for d, _ in ix.search(q)}
        row["common_top10_light_isri"] = len(top["light"] & top["isri"])
        rows.append(row)
    with open("comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)

def main():
    docs = load_docs()
    print("عدد المستندات:", len(docs))
    indexes = {name: Index(docs, name) for name in STEMMERS}
    compare(indexes)
    print("\nاكتب سؤالك | ~كلمة للكلمات المشابهة | exit للخروج")
    while True:
        q = input("\nبحث> ").strip()
        if q == "exit":
            break
        for name in ("light", "isri"):
            ix = indexes[name]
            print(f"\n===== {name.upper()} =====")
            if q.startswith("~"):
                print(ix.similar_terms(q[1:]))
                continue
            print("AND:", len(ix.boolean(q)), "| OR:", len(ix.boolean(q, "or")))
            for d, score in ix.search(q, 3):
                print(f"[حديث {d}] score={score:.3f}\n{docs[d][-300:]}\n")

if __name__ == "__main__":
    main()
