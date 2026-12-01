"""Streamlit app for IRS Assignment 1 Part B (Group G7).

Run:  python -m streamlit run app.py
"""

import nltk
import pandas as pd
import streamlit as st
from nltk import edit_distance as nltk_edit_distance
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

from boolean_retrieval import DOCUMENTS as DEFAULT_DOCUMENTS
from boolean_retrieval import boolean_search, build_index
from edit_distance import build_table, transformation_steps
from permuterm_index import (
    VOCABULARY as DEFAULT_VOCABULARY,
    build_permuterm_index,
    permuterm_rotations,
    wildcard_search,
)

DEFAULT_TEXT = (
    "During the pre-flight inspection, engineers detected hydraulic fluid leakage "
    "near the left landing gear. The maintenance crew replaced the damaged seals "
    "and tested the system before the aircraft was cleared for takeoff."
)

st.set_page_config(page_title="IRS Assignment 1 - Part B", page_icon="🔎", layout="wide")


@st.cache_resource
def load_nltk_data() -> None:
    for package, path in (("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


load_nltk_data()

st.title("Information Retrieval Systems - Assignment 1 Part B")
st.caption("Group G7 | CSE | Text preprocessing, Boolean retrieval, permuterm index and edit distance with NLTK")

tab_pre, tab_bool, tab_perm, tab_edit = st.tabs(
    ["1. Preprocessing", "2. Boolean retrieval", "3. Permuterm index", "4. Edit distance"]
)

# ------------------------------------------------------------ 1. preprocessing
with tab_pre:
    st.subheader("Text preprocessing")
    st.write(
        "Raw text is cleaned and normalised before indexing: lowercasing, tokenization, "
        "removal of punctuation and numbers, stopword removal, then stemming and lemmatization "
        "(shown side by side as alternatives)."
    )
    text = st.text_area("Input text", DEFAULT_TEXT, height=130, key="pre_text")

    if text.strip():
        lowered = text.lower()
        tokens = wordpunct_tokenize(lowered)
        words = [t for t in tokens if t.isalpha()]
        stop_words = set(stopwords.words("english"))
        filtered = [w for w in words if w not in stop_words]
        stemmer, lemmatizer = PorterStemmer(), WordNetLemmatizer()
        stems = [stemmer.stem(w) for w in filtered]
        lemmas = [lemmatizer.lemmatize(w) for w in filtered]

        cols = st.columns(4)
        cols[0].metric("Tokens", len(tokens))
        cols[1].metric("Letters only", len(words))
        cols[2].metric("After stopword removal", len(filtered))
        cols[3].metric("Removed stopwords", len(words) - len(filtered))

        steps = [
            ("1. Lowercasing", lowered),
            ("2. Tokenization", tokens),
            ("3. Removing punctuation and numbers", words),
            ("4. Stopword removal", filtered),
        ]
        for title, value in steps:
            with st.expander(title, expanded=title.startswith(("1", "4"))):
                st.write(value if isinstance(value, str) else ", ".join(value) or "(empty)")
                if not isinstance(value, str):
                    st.caption(f"{len(value)} tokens")

        st.markdown("**5 & 6. Stemming and lemmatization (compared)**")
        st.dataframe(
            pd.DataFrame({"Word": filtered, "Stem (Porter)": stems, "Lemma (WordNet)": lemmas}),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Stems may not be real words (engin, hydraul). The lemmatizer treats every word as a noun by "
            "default, so verb forms such as detected and replaced stay unchanged."
        )
    else:
        st.info("Enter some text to preprocess.")

# ------------------------------------------------------------ 2. boolean
with tab_bool:
    st.subheader("Boolean retrieval")
    st.write(
        "Documents are tokenized and stemmed, then stored in an inverted index. A query combines terms with "
        "`AND`, `OR`, `NOT` and brackets. Precedence is NOT, then AND, then OR."
    )
    default_docs = "\n".join(f"{k}: {v}" for k, v in DEFAULT_DOCUMENTS.items())
    left, right = st.columns([3, 2])
    with left:
        docs_text = st.text_area("Documents (one per line, format `ID: text`)", default_docs, height=190)
    with right:
        query = st.text_input("Boolean query", "(engine OR landing) AND maintenance")
        st.caption("Examples: `hydraulic AND landing`, `hydraulic AND NOT engine`, `NOT hydraulic`")

    documents: dict[str, str] = {}
    for line in docs_text.splitlines():
        if ":" in line:
            doc_id, body = line.split(":", 1)
            if doc_id.strip() and body.strip():
                documents[doc_id.strip()] = body.strip()

    if not documents:
        st.warning("Add at least one document in the form `ID: text`.")
    else:
        index = build_index(documents)
        try:
            matches = boolean_search(query, index, set(documents))
            if matches:
                st.success(f"Matching documents ({len(matches)}): {', '.join(matches)}")
                for doc_id in matches:
                    st.markdown(f"**{doc_id}** - {documents[doc_id]}")
            else:
                st.info("No documents match this query.")
        except ValueError as error:
            st.error(f"Invalid query: {error}")

        with st.expander("Inverted index (stem -> documents)"):
            st.dataframe(
                pd.DataFrame(
                    [(term, ", ".join(sorted(ids))) for term, ids in sorted(index.items())],
                    columns=["Stem", "Documents"],
                ),
                width="stretch",
                hide_index=True,
            )

# ------------------------------------------------------------ 3. permuterm
with tab_perm:
    st.subheader("Permuterm index")
    st.write(
        "An end marker `$` is appended to a word and every cyclic rotation is stored. A wildcard query `X*Y` "
        "is rotated to `Y$X` and matched as a prefix."
    )
    word = st.text_input("Word", "hydraulic").strip()
    try:
        rotations = permuterm_rotations(word)
        st.dataframe(
            pd.DataFrame(
                {"No.": range(1, len(rotations) + 1), "Permuterm (rotation)": rotations,
                 "Original word": word.lower()}
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(f"{len(rotations)} rotations = word length {len(word)} + 1")
    except ValueError as error:
        st.error(str(error))

    st.markdown("**Wildcard search**")
    vocab_text = st.text_area("Vocabulary (comma separated)", ", ".join(DEFAULT_VOCABULARY), height=80)
    vocabulary = sorted({w.strip().lower() for w in vocab_text.split(",") if w.strip().isalpha()})
    wildcard = st.text_input("Wildcard query (exactly one `*`)", "*ine")
    try:
        found = wildcard_search(wildcard, build_permuterm_index(vocabulary))
        prefix, suffix = wildcard.lower().split("*")
        st.write(f"Rotated query: `{suffix}${prefix}`")
        st.success(", ".join(found) if found else "No matching words.")
    except ValueError as error:
        st.error(str(error))

# ------------------------------------------------------------ 4. edit distance
with tab_edit:
    st.subheader("Edit distance")
    st.write(
        "Levenshtein distance: the minimum number of insertions, deletions and replacements (each costs 1) "
        "needed to turn one word into another."
    )
    c1, c2 = st.columns(2)
    source = c1.text_input("Source word", "hydrolics").strip().lower()
    target = c2.text_input("Target word", "hydraulic").strip().lower()

    if not source.isalpha() or not target.isalpha():
        st.error("Both words must contain letters only.")
    else:
        table = build_table(source, target)
        distance = table[-1][-1]
        steps = transformation_steps(source, target, table)
        assert distance == nltk_edit_distance(source, target) == len(steps)

        m1, m2, m3 = st.columns(3)
        m1.metric("Minimum edit distance", distance)
        m2.metric("NLTK edit_distance()", nltk_edit_distance(source, target))
        m3.metric("Operations used", ", ".join(sorted({s.split()[0] for s, _ in steps})) or "none")

        st.markdown("**Distance table** (rows = source, columns = target)")
        row_labels = ["start"] + [f"{i}: {ch}" for i, ch in enumerate(source, 1)]
        col_labels = ["start"] + [f"{j}: {ch}" for j, ch in enumerate(target, 1)]
        frame = pd.DataFrame(table, index=row_labels, columns=col_labels)
        st.dataframe(frame, width="stretch")

        st.markdown("**Transformation steps**")
        if steps:
            rows = [("Start", "-", source)] + [(str(i), op, word) for i, (op, word) in enumerate(steps, 1)]
            st.dataframe(pd.DataFrame(rows, columns=["Step", "Operation", "Word after step"]),
                         width="stretch", hide_index=True)
        else:
            st.info("The words are identical, so no edits are needed.")
