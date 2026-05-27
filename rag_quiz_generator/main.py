import os
import re
from typing import Dict, List, Optional, Set, Tuple
from collections import Counter

import faiss
import fitz  # PyMuPDF
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# ============================================================
# CONFIGURARE GENERALĂ
# ============================================================

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "google/flan-t5-base"

MAX_GENERATION_ATTEMPTS_PER_QUESTION = 3
QUESTION_SIMILARITY_THRESHOLD = 0.82
OPTION_SIMILARITY_THRESHOLD = 0.92
MAX_REPAIR_ATTEMPTS = 1
DEBUG_VALIDATION = False
MAX_STRUCTURED_ATTEMPTS = 0
SHOW_RAW_MODEL_OUTPUT_ON_FAILURE = False
MIN_RELEVANCE_SCORE = 0.10
MAX_OPTION_WORDS = 18


GENERAL_CONCEPTS = {
    "kernel trick": ["kernel trick", "feature space", "mapping"],
    "kernel function": ["kernel function", "similarity", "dot product"],
    "linear to nonlinear": ["linear algorithms", "non-linear", "nonlinear"],
    "dual representation": ["dual representation", "dual form", "alpha"],
    "gram matrix": ["gram matrix", "kernel matrix"],
    "valid kernels": ["valid kernel", "positive semidefinite", "symmetric"],
    "gaussian rbf": ["gaussian kernel", "rbf", "radial basis"],
    "nadaraya watson": ["nadaraya", "watson", "weighted average"],
    "gaussian processes": ["gaussian process", "distribution over functions"],
}

# Stopwords simple pentru extragere rapida de concepte generice
GENERIC_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
    "into", "between", "their", "about", "using", "used", "use", "can", "may", "might", "will", "would",
    "should", "could", "also", "than", "then", "over", "under", "more", "most", "less", "very", "not",
    "all", "any", "some", "such", "only", "each", "other", "many", "much", "both", "through", "across",
    "your", "our", "its", "his", "her", "they", "them", "you", "we", "she", "he", "it", "of", "to",
    "in", "on", "at", "as", "is", "be", "or", "by", "an", "a", "if", "no", "do", "does", "did",
}


FALLBACK_QUESTION_BANK = [
    {
        "concept": "kernel trick",
        "question": "What is the key purpose of the kernel trick?",
        "A": "To compute all coordinates in the transformed feature space explicitly",
        "B": "To compute inner products in feature space without explicit mapping",
        "C": "To eliminate training examples before optimization",
        "D": "To convert every nonlinear model into a decision tree",
        "correct": "B",
        "explanation": "The kernel trick replaces explicit feature mapping with a kernel function that directly computes feature-space inner products.",
    },
    {
        "concept": "kernel function",
        "question": "In kernel methods, what does a kernel function usually measure?",
        "A": "A similarity value between two input points",
        "B": "The number of hidden layers in a model",
        "C": "The exact probability of class membership",
        "D": "The random noise level in labels",
        "correct": "A",
        "explanation": "Kernel functions are used to evaluate similarity, often corresponding to inner products in a feature space.",
    },
    {
        "concept": "linear to nonlinear",
        "question": "Why can linear algorithms solve nonlinear problems when combined with kernels?",
        "A": "Because kernels remove all nonlinear structure",
        "B": "Because kernels map labels directly to integers",
        "C": "Because kernels implicitly represent data in richer feature spaces",
        "D": "Because kernels force all features to be binary",
        "correct": "C",
        "explanation": "A linear method in a transformed feature space can correspond to a nonlinear decision boundary in the original input space.",
    },
    {
        "concept": "dual representation",
        "question": "What is a key idea of the dual representation in kernel-based learning?",
        "A": "The model depends on kernel evaluations between training points",
        "B": "The model ignores training data after initialization",
        "C": "The model requires only one feature dimension",
        "D": "The model can be trained without any objective function",
        "correct": "A",
        "explanation": "In dual form, predictions are built from combinations of kernel values between examples.",
    },
    {
        "concept": "gram matrix",
        "question": "What does the Gram matrix contain in kernel methods?",
        "A": "Only the class labels of the training set",
        "B": "Pairwise kernel values between training examples",
        "C": "Only feature means and variances",
        "D": "The final test predictions",
        "correct": "B",
        "explanation": "The Gram matrix is the matrix of pairwise kernel evaluations over the training set.",
    },
    {
        "concept": "valid kernels",
        "question": "Which condition is required for a kernel to be valid?",
        "A": "It must always produce negative values",
        "B": "It must be asymmetric on all inputs",
        "C": "It must define a symmetric, positive semidefinite Gram matrix",
        "D": "It must be linear in the original input space",
        "correct": "C",
        "explanation": "A valid kernel must produce a symmetric kernel matrix that is positive semidefinite for any finite dataset.",
    },
    {
        "concept": "gaussian rbf",
        "question": "What is a core property of the Gaussian (RBF) kernel?",
        "A": "Similarity decreases as distance between points increases",
        "B": "It depends only on class labels",
        "C": "It cannot be used in regression settings",
        "D": "It always creates a finite two-dimensional feature map",
        "correct": "A",
        "explanation": "The Gaussian/RBF kernel is distance-based: closer points receive higher similarity values.",
    },
    {
        "concept": "nadaraya watson",
        "question": "How does the Nadaraya-Watson estimator make predictions?",
        "A": "By taking a weighted average of target values",
        "B": "By selecting a completely random target",
        "C": "By using only the farthest training point",
        "D": "By solving a hard-margin classification problem",
        "correct": "A",
        "explanation": "Nadaraya-Watson computes predictions as weighted averages, with weights determined by kernel similarity.",
    },
    {
        "concept": "gaussian processes",
        "question": "How is a Gaussian Process typically interpreted?",
        "A": "As a fixed deterministic polynomial",
        "B": "As a probability distribution over functions",
        "C": "As a simple nearest-neighbor lookup table",
        "D": "As a non-probabilistic clustering algorithm",
        "correct": "B",
        "explanation": "A Gaussian Process defines a distribution over possible functions, with finite subsets jointly Gaussian.",
    },
]


# ============================================================
# 1. CURATARE TEXT
# ============================================================

def clean_extracted_text(text: str) -> str:
    """Curata textul extras din PDF si elimina artefacte frecvente."""
    replacements = {
        "funcƟon": "function",
        "funcƟons": "functions",
        "classiﬁcaƟon": "classification",
        "classificaƟon": "classification",
        "representaƟon": "representation",
        "substituƟon": "substitution",
        "BoƩom": "Bottom",
        "StaƟsƟcal": "Statistical",
        "Stascal": "Statistical",
        "Artiﬁcial": "Artificial",
        "hƩp": "http",
        "Seƫng": "Setting",
        "Seƫngs": "Settings",
        "": "-",
        "●": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "ﬁ": "fi",
        "ﬂ": "fl",
        "Ɵ": "ti",
        "\u00ad": "",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    cleaned_lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            cleaned_lines.append("")
            continue

        if re.search(r"---\s*page\s*\d+\s*---", line.lower()):
            continue

        if len(line) <= 2 and not any(c.isalpha() for c in line):
            continue

        letters = sum(c.isalpha() for c in line)
        if letters == 0 and len(line) < 10:
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


# ============================================================
# 2. CITIRE PDF
# ============================================================

def read_pdf(pdf_path: str) -> str:
    """Extrage textul din PDF fara markeri de pagina in context."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF-ul nu exista: {pdf_path}")

    print("\nSe citeste PDF-ul...")
    print("PDF:", pdf_path)

    document = fitz.open(pdf_path)
    pages_text = []
    for page in document:
        text = page.get_text()
        if text.strip():
            pages_text.append(text)
    document.close()

    full_text = clean_extracted_text("\n\n".join(pages_text))
    if not full_text.strip():
        raise ValueError("Nu s-a putut extrage text util din PDF. PDF-ul poate fi scanat ca imagine.")

    print("Text extras cu succes.")
    print("Numar caractere extrase:", len(full_text))
    return full_text


# ============================================================
# 3. CHUNKING
# ============================================================

def create_chunks_from_text(text: str) -> List[Dict]:
    """Imparte textul in chunk-uri curate si utile pentru RAG."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)

    all_chunks = []
    for raw_chunk in raw_chunks:
        chunk_text = clean_extracted_text(raw_chunk)
        if len(chunk_text) < 250:
            continue
        if sum(c.isalpha() for c in chunk_text) < 120:
            continue

        all_chunks.append({
            "chunk_id": len(all_chunks),
            "text": chunk_text,
        })

    if not all_chunks:
        raise ValueError("Nu s-au putut crea chunk-uri utile din PDF.")

    print("\nChunking finalizat.")
    print("Total chunks curate:", len(all_chunks))
    return all_chunks


# ============================================================
# 4. EMBEDDINGS + FAISS
# ============================================================

def build_faiss_index(all_chunks: List[Dict]):
    """Creeaza embeddings si index FAISS cu cosine similarity."""
    print("\nSe incarca modelul de embeddings...")
    print("Model embeddings:", EMBEDDING_MODEL_NAME)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [c["text"] for c in all_chunks]
    print("Se creeaza embeddings pentru PDF...")
    embeddings = embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=True).astype("float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print("FAISS index creat.")
    print("Dimensiune embeddings:", embeddings.shape)
    print("Numar chunk-uri indexate:", index.ntotal)
    return embedding_model, index


# ============================================================
# 5. RETRIEVAL
# ============================================================

def retrieve(query: str, embedding_model, index, all_chunks: List[Dict], k: int = 5) -> List[Dict]:
    """Returneaza cele mai relevante chunk-uri pentru un query."""
    query_embedding = embedding_model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_embedding)
    scores, indices = index.search(query_embedding, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "chunk_id": all_chunks[idx]["chunk_id"],
            "text": all_chunks[idx]["text"],
            "score": float(score),
        })
    return results


# ============================================================
# 6. DIVERSITATE SI VALIDARE
# ============================================================

def normalize_for_similarity(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_set(text: str) -> Set[str]:
    return set(normalize_for_similarity(text).split())


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta or not tb:
        return 0.0
    return len(ta.intersection(tb)) / len(ta.union(tb))


def sentence_split(text: str) -> List[str]:
    text = clean_extracted_text(text)
    parts = re.split(r"(?<=[\.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 20]


def relevance_score(parsed: Dict[str, str], context: str) -> float:
    """Scor simplu de relevanta: intrebare + raspuns corect vs context."""
    correct_text = parsed.get(parsed.get("correct", "A"), "")
    probe = f"{parsed.get('question', '')} {correct_text}"
    return jaccard_similarity(probe, context)


def extract_question_stem(question_text: str) -> str:
    match = re.search(r"Question:\s*(.+)", question_text, flags=re.IGNORECASE)
    return match.group(1).strip() if match else normalize_for_similarity(question_text)[:200]


def extract_generic_keywords(text: str, top_k: int = 6) -> List[str]:
    """Extrage termeni importanti dintr-un chunk (domain-agnostic)."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text.lower())
    tokens = [t for t in tokens if t not in GENERIC_STOPWORDS and not t.isdigit()]
    counts = Counter(tokens)
    return [w for w, _ in counts.most_common(top_k)]


def detect_chunk_concepts(text: str) -> Set[str]:
    lower = text.lower()
    matched = set()
    for concept, kws in GENERAL_CONCEPTS.items():
        if any(k in lower for k in kws):
            matched.add(concept)
    # Pentru orice domeniu, adaugam si concepte lexicale generice
    for kw in extract_generic_keywords(text, top_k=4):
        matched.add(f"kw:{kw}")
    return matched


def select_informative_chunks_diverse(all_chunks: List[Dict], num_chunks: int = 8) -> List[Dict]:
    """Selecteaza chunk-uri informative cu acoperire de concepte cat mai diversa."""
    scored = []
    for chunk in all_chunks:
        text = chunk["text"]
        cleaned = clean_context_for_generation(text)
        if len(cleaned) < 180:
            continue

        concepts = detect_chunk_concepts(text)
        length = len(text)

        keyword_score = len(concepts)
        length_score = 2 if 400 <= length <= 1400 else 1 if 250 <= length < 400 or 1400 < length <= 1800 else 0
        low = text.lower()
        quality_penalty = 0
        if "top graph" in low or "bottom graph" in low:
            quality_penalty += 2
        if "http://" in low or "https://" in low:
            quality_penalty += 1
        if "video lecture" in low:
            quality_penalty += 1
        if "urenotes/" in low:
            quality_penalty += 1
        final_score = keyword_score * 2 + length_score - quality_penalty
        scored.append((final_score, concepts, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    selected = []
    covered_concepts: Set[str] = set()

    # Greedy pe diversitate de concepte, apoi pe scor.
    while len(selected) < num_chunks and scored:
        best_idx = None
        best_value = -10**9
        for idx, (base_score, concepts, chunk) in enumerate(scored):
            novelty = len(concepts - covered_concepts)
            redundancy = sum(jaccard_similarity(chunk["text"], s["text"]) for s in selected) / max(1, len(selected))
            value = base_score + novelty * 3 - redundancy * 3
            if value > best_value:
                best_value = value
                best_idx = idx

        _, concepts, chosen = scored.pop(best_idx)
        selected.append(chosen)
        covered_concepts.update(concepts)

    if not selected:
        return all_chunks[:num_chunks]
    return selected


def parse_generated_question(raw_text: str) -> Optional[Dict[str, str]]:
    """Extrage campurile necesare din output-ul modelului."""
    text = clean_extracted_text(raw_text)

    patterns = {
        "question": r"Question:\s*(.+?)(?=\n\s*[Aa][\)\.:\-]|\Z)",
        "A": r"\n\s*[Aa][\)\.:\-]\s*(.+?)(?=\n\s*[Bb][\)\.:\-]|\Z)",
        "B": r"\n\s*[Bb][\)\.:\-]\s*(.+?)(?=\n\s*[Cc][\)\.:\-]|\Z)",
        "C": r"\n\s*[Cc][\)\.:\-]\s*(.+?)(?=\n\s*[Dd][\)\.:\-]|\Z)",
        "D": r"\n\s*[Dd][\)\.:\-]\s*(.+?)(?=\n\s*Correct\s*answer:|\n\s*Answer:|\Z)",
        "correct": r"(?:Correct\s*answer|Answer):\s*([ABCD])\)?\b",
        "explanation": r"Explanation:\s*(.+)$",
    }

    parsed = {}
    for key, pat in patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE | re.DOTALL)
        if not m:
            return parse_flexible_mcq(text)
        parsed[key] = clean_extracted_text(m.group(1))

    parsed["correct"] = parsed["correct"].upper()
    return sanitize_parsed_question(parsed)


def parse_flexible_mcq(text: str) -> Optional[Dict[str, str]]:
    """Fallback parser pentru outputuri FLAN-T5 mai putin stricte."""
    text = clean_extracted_text(text)
    if not text:
        return None

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    # 1) Detecteaza intrebare din prima linie cu '?', altfel prima linie utila.
    question_line = None
    for ln in lines:
        if "?" in ln:
            question_line = ln
            break
    if question_line is None:
        question_line = lines[0]

    # Daca modelul da totul intr-o singura linie cu "Options:", pastram doar partea de intrebare.
    if "options:" in question_line.lower():
        question_line = re.split(r"options\s*:", question_line, flags=re.IGNORECASE)[0].strip()

    question_line = re.sub(r"^(question\s*:\s*|\d+[\)\.]\s*)", "", question_line, flags=re.IGNORECASE).strip()

    # 2) Extrage optiunile in cat mai multe formate.

    # Caz foarte frecvent FLAN-T5: "Options:A ...B ...C ...D ..." pe o singura linie.
    inline = re.search(
        r"Options\s*:\s*A\s*(.*?)\.\s*B\s*(.*?)\.\s*C\s*(.*?)\.\s*D\s*(.*?)"
        r"(?:\.\s*(?:Correct\s*answer|Answer)\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if inline:
        a_txt = clean_extracted_text(inline.group(1))
        b_txt = clean_extracted_text(inline.group(2))
        c_txt = clean_extracted_text(inline.group(3))
        d_txt = clean_extracted_text(inline.group(4))

        corr_match = re.search(r"(?:Correct\s*answer|Answer)\s*:\s*([ABCD1-4])\)?", text, flags=re.IGNORECASE)
        if corr_match:
            c = corr_match.group(1).upper()
            correct = {"1": "A", "2": "B", "3": "C", "4": "D"}.get(c, c)
        else:
            correct = "A"

        expl_match = re.search(r"Explanation\s*:\s*(.+)$", text, flags=re.IGNORECASE | re.DOTALL)
        explanation = clean_extracted_text(expl_match.group(1)) if expl_match else "This answer is supported by the PDF context."

        return sanitize_parsed_question({
            "question": question_line,
            "A": a_txt,
            "B": b_txt,
            "C": c_txt,
            "D": d_txt,
            "correct": correct,
            "explanation": explanation,
        })
    option_matches = re.findall(
        r"(?:^|\n)\s*(?:[Aa-dD]|[1-4])[\)\.:\-]\s*(.+?)(?=(?:\n\s*(?:[Aa-dD]|[1-4])[\)\.:\-])|\n\s*(?:Correct\s*answer|Answer|Explanation)\s*:|\Z)",
        "\n" + text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if len(option_matches) < 4:
        # Incearca split dupa ';' sau ' | '
        candidates = re.split(r"\s*[;|]\s*", text)
        candidates = [c.strip() for c in candidates if len(c.strip()) > 8]
        if len(candidates) >= 5:
            option_matches = candidates[1:5]

    if len(option_matches) < 4:
        return None

    opts = [clean_extracted_text(x) for x in option_matches[:4]]

    # 3) Extrage raspunsul corect.
    corr_match = re.search(r"(?:Correct\s*answer|Answer)\s*:\s*([ABCD1-4])\)?", text, flags=re.IGNORECASE)
    if corr_match:
        c = corr_match.group(1).upper()
        correct = {"1": "A", "2": "B", "3": "C", "4": "D"}.get(c, c)
    else:
        # Default robust: alegem A daca lipseste explicit.
        correct = "A"

    expl_match = re.search(r"Explanation\s*:\s*(.+)$", text, flags=re.IGNORECASE | re.DOTALL)
    explanation = clean_extracted_text(expl_match.group(1)) if expl_match else "This answer is supported by the PDF context."

    return sanitize_parsed_question({
        "question": question_line,
        "A": opts[0],
        "B": opts[1],
        "C": opts[2],
        "D": opts[3],
        "correct": correct,
        "explanation": explanation,
    })


def sanitize_parsed_question(parsed: Dict[str, str]) -> Dict[str, str]:
    """Curata campurile parse-uite ca sa reduca zgomotul FLAN-T5."""
    cleaned = dict(parsed)
    cleaned["question"] = re.sub(r"\s+", " ", cleaned.get("question", "")).strip()
    cleaned["question"] = re.split(r"\bOptions\s*:", cleaned["question"], flags=re.IGNORECASE)[0].strip()

    for key in ["A", "B", "C", "D"]:
        opt = clean_extracted_text(cleaned.get(key, ""))
        opt = re.sub(r"\b(?:Correct\s*answer|Answer|Explanation)\s*:.*$", "", opt, flags=re.IGNORECASE)
        opt = re.split(r"\b[A-D][\)\.:\-]\s", opt)[0].strip() if re.search(r"\b[A-D][\)\.:\-]\s", opt) else opt
        opt = re.sub(r"\s+", " ", opt).strip(" .;,-")

        # Daca optiunea e prea lunga, pastreaza prima propozitie utila.
        if len(opt.split()) > 26:
            sentence_chunks = re.split(r"(?<=[\.!?])\s+", opt)
            if sentence_chunks:
                opt = sentence_chunks[0].strip(" .;,-")

        # Hard cap pe numar de cuvinte pentru optiuni clare.
        words = opt.split()
        if len(words) > MAX_OPTION_WORDS:
            opt = " ".join(words[:MAX_OPTION_WORDS]).strip(" .;,-")

        cleaned[key] = opt

    expl = clean_extracted_text(cleaned.get("explanation", ""))
    expl = re.sub(r"\s+", " ", expl).strip()
    cleaned["explanation"] = expl[:260]
    cleaned["correct"] = cleaned.get("correct", "A").upper()[:1]
    return cleaned


def has_duplicate_options(parsed: Dict[str, str]) -> bool:
    opts = [normalize_for_similarity(parsed[x]) for x in ["A", "B", "C", "D"]]
    for i in range(4):
        for j in range(i + 1, 4):
            if opts[i] == opts[j]:
                return True
            if jaccard_similarity(opts[i], opts[j]) >= OPTION_SIMILARITY_THRESHOLD:
                return True
    return False


def is_valid_question(parsed: Optional[Dict[str, str]], context: str, used_stems: List[str]) -> Tuple[bool, str]:
    """Valideaza formatul, continutul si unicitatea intrebarii."""
    if parsed is None:
        return False, "parse_failed"

    bad_markers = ["--- page", "top graph", "bottom graph", "boom graph"]
    all_text = " ".join([parsed["question"], parsed["A"], parsed["B"], parsed["C"], parsed["D"], parsed["explanation"]]).lower()
    if any(marker in all_text for marker in bad_markers):
        return False, "bad_marker"

    if parsed["correct"] not in {"A", "B", "C", "D"}:
        return False, "invalid_correct_answer"

    if "options:" in parsed["question"].lower() or "answer:" in parsed["question"].lower():
        return False, "question_contains_format_noise"

    generic_banned = [
        "which of the following statements is true",
        "which of the following is true",
        "which statement is true",
    ]
    qlow = parsed["question"].lower()
    if any(x in qlow for x in generic_banned):
        return False, "generic_question_style"

    if has_duplicate_options(parsed):
        return False, "duplicate_options"

    if len(parsed["question"]) < 12 or len(parsed["question"]) > 320:
        return False, "bad_question_length"

    for key in ["A", "B", "C", "D"]:
        opt = parsed[key]
        if len(opt) < 4 or len(opt) > 220:
            return False, "bad_option_length"
        if len(opt.split()) > MAX_OPTION_WORDS:
            return False, "option_too_long"
        if "answer:" in opt.lower() or "options:" in opt.lower():
            return False, "option_contains_format_noise"
        if re.search(r"\b[A-D][\)\.:\-]\s", opt):
            return False, "nested_option_noise"

    # Previne copierea chunk-ului brut.
    if jaccard_similarity(parsed["question"], context) > 0.9:
        return False, "copied_from_context"

    # Intrebarea trebuie sa fie relevanta pentru context.
    score = relevance_score(parsed, context)
    if score < MIN_RELEVANCE_SCORE:
        return False, "low_relevance"

    # Previne intrebari prea similare intre ele.
    stem = normalize_for_similarity(parsed["question"])
    for prev in used_stems:
        if jaccard_similarity(stem, prev) >= QUESTION_SIMILARITY_THRESHOLD:
            return False, "too_similar_to_previous"

    return True, "ok"


def try_repair_generated_text(raw_text: str) -> Optional[Dict[str, str]]:
    """Incearca sa repare output-ul modelului cand formatul nu este perfect."""
    text = clean_extracted_text(raw_text)

    # Normalizare etichete frecvente
    text = re.sub(r"Correct\s*Answer\s*:", "Correct answer:", text, flags=re.IGNORECASE)
    text = re.sub(r"Ans\s*:\s*([ABCD])", r"Correct answer: \1", text, flags=re.IGNORECASE)

    # Daca raspunsul corect e de forma "B)"
    text = re.sub(r"Correct answer:\s*([ABCD])\)", r"Correct answer: \1", text, flags=re.IGNORECASE)

    # Daca raspunsul corect este textul complet al unei optiuni, il mapam la litera.
    answer_text_match = re.search(r"(?:Correct\s*answer|Answer):\s*(.+)$", text, flags=re.IGNORECASE | re.MULTILINE)
    if answer_text_match and not re.search(r"(?:Correct\s*answer|Answer):\s*[ABCD]\)?\b", text, flags=re.IGNORECASE):
        parsed_tmp = parse_generated_question(text + "\nExplanation: temp")
        if parsed_tmp is not None:
            candidate_answer = normalize_for_similarity(answer_text_match.group(1))
            for option_letter in ["A", "B", "C", "D"]:
                if normalize_for_similarity(parsed_tmp[option_letter]) == candidate_answer:
                    text = re.sub(r"(?:Correct\s*answer|Answer):\s*.+$", f"Correct answer: {option_letter}", text, flags=re.IGNORECASE | re.MULTILINE)
                    break

    # Daca lipseste Explanation, adaugam una minima pentru a mentine formatul cerut.
    if "Explanation:" not in text:
        text = text.strip() + "\nExplanation: This answer follows directly from the provided PDF context."

    return parse_generated_question(text)


def parse_structured_line(raw_text: str) -> Optional[Dict[str, str]]:
    """Parseaza un format compact: Question|||A|||B|||C|||D|||Correct|||Explanation."""
    text = clean_extracted_text(raw_text)
    # Uneori modelul adauga prefixe; luam linia cu cele mai multe delimitatoare.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None

    best_line = max(lines, key=lambda x: x.count("|||"))
    parts = [p.strip() for p in best_line.split("|||")]
    if len(parts) < 7:
        return None

    q, a, b, c, d, corr, expl = parts[:7]
    corr = corr.upper().replace("CORRECT ANSWER:", "").replace("ANSWER:", "").strip()
    corr = corr[:1] if corr else ""

    parsed = {
        "question": re.sub(r"^Question:\s*", "", q, flags=re.IGNORECASE).strip(),
        "A": re.sub(r"^[Aa][\)\.:\-]\s*", "", a).strip(),
        "B": re.sub(r"^[Bb][\)\.:\-]\s*", "", b).strip(),
        "C": re.sub(r"^[Cc][\)\.:\-]\s*", "", c).strip(),
        "D": re.sub(r"^[Dd][\)\.:\-]\s*", "", d).strip(),
        "correct": corr,
        "explanation": re.sub(r"^Explanation:\s*", "", expl, flags=re.IGNORECASE).strip(),
    }
    return parsed


def format_question(question_number: int, parsed: Dict[str, str]) -> str:
    """Formateaza strict intrebarea in formatul cerut."""
    return (
        f"Question {question_number}:\n"
        f"Question: {parsed['question']}\n"
        f"A) {parsed['A']}\n"
        f"B) {parsed['B']}\n"
        f"C) {parsed['C']}\n"
        f"D) {parsed['D']}\n"
        f"Correct answer: {parsed['correct']}\n"
        f"Explanation: {parsed['explanation']}"
    )


def fallback_question_from_context(
    context: str,
    question_number: int,
    used_fallback_indices: Set[int],
    used_stems: List[str],
) -> str:
    """Alege fallback relevant contextului; daca nu exista, genereaza fallback generic."""
    context_concepts = detect_chunk_concepts(context)
    # Pentru PDF-uri non-kernel, folosim fallback contextual generic direct.
    has_kernel_specific = any(not c.startswith("kw:") for c in context_concepts)
    if not has_kernel_specific:
        return build_generic_fallback_question(context, question_number, used_stems)

    candidates: List[Tuple[int, int]] = []
    for idx, item in enumerate(FALLBACK_QUESTION_BANK):
        if idx in used_fallback_indices:
            continue

        stem = normalize_for_similarity(item["question"])
        if any(jaccard_similarity(stem, prev) >= QUESTION_SIMILARITY_THRESHOLD for prev in used_stems):
            continue

        score = 3 if item["concept"] in context_concepts else 1
        candidates.append((score, idx))

    if not candidates:
        # Daca s-au consumat toate fallback-urile, reutilizam cu varianta cea mai putin similara.
        best_idx = 0
        best_sim = 10.0
        for idx, item in enumerate(FALLBACK_QUESTION_BANK):
            stem = normalize_for_similarity(item["question"])
            sim = max([jaccard_similarity(stem, p) for p in used_stems], default=0.0)
            if sim < best_sim:
                best_sim = sim
                best_idx = idx
        chosen_idx = best_idx
    else:
        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen_idx = candidates[0][1]

    if chosen_idx is not None and 0 <= chosen_idx < len(FALLBACK_QUESTION_BANK):
        used_fallback_indices.add(chosen_idx)
        item = FALLBACK_QUESTION_BANK[chosen_idx]
        parsed = {
            "question": item["question"],
            "A": item["A"],
            "B": item["B"],
            "C": item["C"],
            "D": item["D"],
            "correct": item["correct"],
            "explanation": item["explanation"],
        }
        used_stems.append(normalize_for_similarity(parsed["question"]))
        return format_question(question_number, parsed)

    # Fallback generic pentru orice PDF/domeniu
    return build_generic_fallback_question(context, question_number, used_stems)


def build_generic_fallback_question(context: str, question_number: int, used_stems: List[str]) -> str:
    """Construieste fallback relevant contextului, pentru orice domeniu."""
    clean_ctx = clean_context_for_generation(context)
    keywords = extract_generic_keywords(clean_ctx, top_k=10)
    if len(keywords) < 5:
        keywords = keywords + ["concept", "method", "application", "process", "result"]

    # Luam o fraza informativa ca baza factuala.
    sentences = sentence_split(clean_ctx)
    if not sentences:
        sentences = [clean_ctx[:220]] if clean_ctx else ["The document discusses a main concept and its practical use."]

    def sentence_quality(s: str) -> float:
        score = len(set(extract_generic_keywords(s, top_k=5)))
        if "?" in s:
            score -= 1
        if len(s) > 220:
            score -= 0.5
        return score

    core_sentence = max(sentences, key=sentence_quality)
    focus = keywords[0]
    question = f"What is the best description of '{focus}' in the provided document context?"

    # Optiune corecta derivata factual din context.
    correct_option = core_sentence.strip().rstrip(".") + "."

    # Distractori scurti, plauzibili, dar contrazic contextul.
    distractors = [
        f"{focus.capitalize()} is described as unrelated to the main subject of the document.",
        f"{focus.capitalize()} is presented as a random artifact without a clear role.",
        f"The text states that {focus} is never connected to practical applications.",
    ]

    options = [correct_option] + distractors
    rotate = question_number % 4
    options = options[rotate:] + options[:rotate]
    correct_letter = ["A", "B", "C", "D"][options.index(correct_option)]

    parsed = {
        "question": question,
        "A": options[0][:220],
        "B": options[1][:220],
        "C": options[2][:220],
        "D": options[3][:220],
        "correct": correct_letter,
        "explanation": f"The correct option paraphrases a sentence explicitly present in the provided PDF context.",
    }

    # Asiguram unicitate minima intre fallback-uri
    stem = normalize_for_similarity(parsed["question"])
    if any(jaccard_similarity(stem, prev) >= QUESTION_SIMILARITY_THRESHOLD for prev in used_stems):
        parsed["question"] = f"Based on the provided context, which statement about '{focus}' is most accurate?"

    used_stems.append(normalize_for_similarity(parsed["question"]))
    return format_question(question_number, parsed)


# ============================================================
# 7. MODEL GENERATIV
# ============================================================

def load_generation_model():
    """Incarca FLAN-T5 pe CPU."""
    print("\nSe incarca modelul de generare...")
    print("Model generare:", GENERATION_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL_NAME)
    model.to(torch.device("cpu"))
    model.eval()
    print("Modelul de generare a fost incarcat pe CPU.")
    return tokenizer, model


# ============================================================
# 8. GENERARE INTREBARE INDIVIDUALA
# ============================================================

def generate_single_question(
    context: str,
    tokenizer,
    model,
    question_number: int,
    used_stems: List[str],
    used_fallback_indices: Set[int],
    allow_fallback: bool = True,
) -> str:
    """Genereaza o intrebare; daca output-ul e invalid, aplica fallback divers."""
    cleaned_context = clean_context_for_generation(context)

    prompt = f"""
Create exactly one multiple-choice question from the context.

Use only context information.
Do not include page markers.
Do not copy raw context paragraphs.
All options must be different.

Output format (must be exact):
Question: ...
A) ...
B) ...
C) ...
D) ...
Correct answer: A or B or C or D
Explanation: ...

Context:
{cleaned_context}
"""

    for _ in range(MAX_GENERATION_ATTEMPTS_PER_QUESTION):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=220,
                min_new_tokens=70,
                do_sample=False,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        parsed = parse_generated_question(generated)
        if DEBUG_VALIDATION and SHOW_RAW_MODEL_OUTPUT_ON_FAILURE and parsed is None:
            preview = generated.replace("\n", " ")[:280]
            print(f"  - output brut model (preview): {preview}")

        # Incearca o reparare simpla de format daca parsingul initial esueaza.
        if parsed is None:
            for _ in range(MAX_REPAIR_ATTEMPTS):
                parsed = try_repair_generated_text(generated)
                if parsed is not None:
                    break

        valid, reason = is_valid_question(parsed, context, used_stems)
        if valid:
            used_stems.append(normalize_for_similarity(parsed["question"]))
            return format_question(question_number, parsed)
        if DEBUG_VALIDATION:
            print(f"  - tentativa respinsa ({reason})")

    # A doua strategie: format compact usor de parsat.
    compact_prompt = f"""
Using ONLY this context, output exactly one line with 7 fields separated by |||.
Format:
Question text|||Option A|||Option B|||Option C|||Option D|||Correct letter (A/B/C/D)|||Short explanation

Rules:
- No extra text.
- Options must be different.
- Correct letter must match one option.

Context:
{context}
"""

    for _ in range(MAX_STRUCTURED_ATTEMPTS):
        inputs = tokenizer(compact_prompt, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=180,
                min_new_tokens=40,
                do_sample=False,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        parsed = parse_structured_line(generated)
        if DEBUG_VALIDATION and SHOW_RAW_MODEL_OUTPUT_ON_FAILURE and parsed is None:
            preview = generated.replace("\n", " ")[:280]
            print(f"  - output compact brut (preview): {preview}")
        valid, reason = is_valid_question(parsed, context, used_stems)
        if valid:
            used_stems.append(normalize_for_similarity(parsed["question"]))
            return format_question(question_number, parsed)
        if DEBUG_VALIDATION:
            print(f"  - tentativa compacta respinsa ({reason})")

    if not allow_fallback:
        return ""

    print(f"Intrebarea {question_number} nu a trecut validarile. Folosesc fallback divers.")
    return fallback_question_from_context(context, question_number, used_fallback_indices, used_stems)


def clean_context_for_generation(context: str) -> str:
    """Reduce zgomotul din chunk inainte de generare."""
    lines = []
    for line in context.splitlines():
        l = line.strip()
        if not l:
            continue
        low = l.lower()
        if "http://" in low or "https://" in low:
            continue
        if "top graph" in low or "bottom graph" in low:
            continue
        if "video lecture" in low:
            continue
        if "polynomial basis functions" in low:
            continue
        if "odd degrees" in low or "even degrees" in low:
            continue
        if "top graph" in low or "bottom graph" in low:
            continue
        if "straight green diagonal line" in low or "u-shaped parabolas" in low:
            continue
        if "urenotes/" in low:
            continue
        if len(l) < 3:
            continue
        lines.append(l)

    text = "\n".join(lines)
    return text[:1400]


# ============================================================
# 9. GENERARE QUIZ
# ============================================================

def generate_quiz_from_pdf(
    topic: str,
    num_questions: int,
    embedding_model,
    index,
    all_chunks: List[Dict],
    generator,
    k: int = 5,
):
    """Genereaza quiz final cu diversitate, anti-duplicare si fallback robust."""
    tokenizer, model = generator
    topic_lower = topic.lower().strip()

    if topic_lower == "general":
        # Luam mai multe chunk-uri pentru a creste diversitatea.
        retrieved_chunks = select_informative_chunks_diverse(all_chunks, num_chunks=max(num_questions * 2, 8))
    else:
        retrieved_chunks = retrieve(topic, embedding_model, index, all_chunks, k=max(k, num_questions * 2))

    if not retrieved_chunks:
        raise ValueError("Nu au fost gasite fragmente relevante in PDF.")

    questions = []
    used_stems: List[str] = []
    used_fallback_indices: Set[int] = set()

    for i in range(1, num_questions + 1):
        print(f"Se genereaza intrebarea {i}/{num_questions}...")

        question = ""
        # Inainte de fallback, incercam mai multe chunk-uri ca sa evitam esecuri locale.
        for shift in range(len(retrieved_chunks)):
            context_chunk = retrieved_chunks[((i - 1) + shift) % len(retrieved_chunks)]
            context = context_chunk["text"]
            question = generate_single_question(
                context=context,
                tokenizer=tokenizer,
                model=model,
                question_number=i,
                used_stems=used_stems,
                used_fallback_indices=used_fallback_indices,
                allow_fallback=False,
            )
            if question:
                break

        if not question:
            # Ultima sansa: fallback contextual pe primul chunk candidat.
            fallback_context = retrieved_chunks[(i - 1) % len(retrieved_chunks)]["text"]
            question = fallback_question_from_context(
                fallback_context,
                i,
                used_fallback_indices,
                used_stems,
            )

        questions.append(question)

    return "\n\n".join(questions), retrieved_chunks[: max(num_questions, 5)]


# ============================================================
# 10. UTILITARE I/O
# ============================================================

def print_sources(sources: List[Dict]) -> None:
    print("\nSurse recuperate din PDF:")
    print("=" * 80)
    for i, source in enumerate(sources, start=1):
        print(f"\nSOURCE {i}")
        print("Chunk ID:", source["chunk_id"])
        if "score" in source:
            print("Similarity score:", round(source["score"], 4))
        else:
            print("Similarity score: selected automatically")
        print("Text:")
        print(source["text"][:1000])
        print("-" * 80)


def save_quiz_to_file(pdf_path: str, topic: str, quiz_text: str, sources: List[Dict], filename: str = "generated_quiz.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("Automatic Quiz Generation using RAG\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"PDF source: {pdf_path}\n")
        f.write(f"Topic: {topic}\n\n")
        f.write("Generated Quiz:\n")
        f.write("-" * 80 + "\n")
        f.write(quiz_text)
        f.write("\n\nRetrieved Sources:\n")
        f.write("-" * 80 + "\n")

        for i, source in enumerate(sources, start=1):
            f.write(f"\nSOURCE {i}\n")
            f.write(f"Chunk ID: {source['chunk_id']}\n")
            if "score" in source:
                f.write(f"Similarity score: {source['score']:.4f}\n")
            else:
                f.write("Similarity score: selected automatically\n")
            f.write("Text:\n")
            f.write(source["text"])
            f.write("\n" + "-" * 80 + "\n")

    print(f"\nQuiz salvat in fisierul: {filename}")


# ============================================================
# 11. MENIU INTERACTIV
# ============================================================

def interactive_menu(pdf_path, embedding_model, index, all_chunks, generator):
    while True:
        print("\n" + "=" * 80)
        print("RAG PDF QUIZ GENERATOR")
        print("=" * 80)
        print("1. Genereaza quiz din PDF")
        print("2. Testeaza retrieval pe PDF")
        print("3. Afiseaza primele chunk-uri")
        print("4. Iesire")

        choice = input("\nAlege optiunea: ").strip()

        if choice == "1":
            topic = input("Introdu topicul pentru quiz, sau scrie 'general': ").strip() or "general"
            try:
                num_questions = int(input("Numar intrebari: "))
            except ValueError:
                num_questions = 5

            if num_questions <= 0:
                num_questions = 5

            quiz, sources = generate_quiz_from_pdf(
                topic=topic,
                num_questions=num_questions,
                embedding_model=embedding_model,
                index=index,
                all_chunks=all_chunks,
                generator=generator,
                k=5,
            )

            print("\nQUIZ GENERAT:")
            print("=" * 80)
            print(quiz)
            print_sources(sources)

            save_choice = input("\nVrei sa salvezi quiz-ul in fisier? da/nu: ").lower().strip()
            if save_choice in ["da", "d", "yes", "y"]:
                filename = input("Nume fisier, ex generated_quiz.txt: ").strip() or "generated_quiz.txt"
                save_quiz_to_file(pdf_path=pdf_path, topic=topic, quiz_text=quiz, sources=sources, filename=filename)

        elif choice == "2":
            query = input("Introdu intrebarea sau topicul pentru retrieval: ").strip()
            if not query:
                print("Query gol. Incearca din nou.")
                continue
            results = retrieve(query, embedding_model, index, all_chunks, k=5)
            print_sources(results)

        elif choice == "3":
            print("\nPrimele chunk-uri curate:")
            print("=" * 80)
            for chunk in all_chunks[:5]:
                print("\nCHUNK ID:", chunk["chunk_id"])
                print(chunk["text"][:1000])
                print("-" * 80)

        elif choice == "4":
            print("Program inchis.")
            break
        else:
            print("Optiune invalida.")


# ============================================================
# 12. MAIN
# ============================================================

def main():
    print("=" * 80)
    print("AUTOMATIC QUIZ GENERATION FROM PDF USING RAG")
    print("=" * 80)

    pdf_path = input("\nIntrodu path-ul PDF-ului: ").strip()
    if pdf_path.startswith('"') and pdf_path.endswith('"'):
        pdf_path = pdf_path[1:-1]

    text = read_pdf(pdf_path)
    all_chunks = create_chunks_from_text(text)
    embedding_model, index = build_faiss_index(all_chunks)
    generator = load_generation_model()

    interactive_menu(
        pdf_path=pdf_path,
        embedding_model=embedding_model,
        index=index,
        all_chunks=all_chunks,
        generator=generator,
    )


if __name__ == "__main__":
    main()
