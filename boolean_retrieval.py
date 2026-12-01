"""Boolean retrieval over a small document collection using NLTK."""

import re
from textwrap import fill

from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer


DOCUMENTS = {
    "D1": "Hydraulic leakage was detected near the landing gear during inspection.",
    "D2": "Engine maintenance requires inspection of turbine blades and fuel systems.",
    "D3": "Pilots reported engine vibration and hydraulic warnings at takeoff.",
    "D4": "Avionics software update improved navigation and autopilot performance.",
    "D5": "Landing gear maintenance includes tire replacement and hydraulic testing.",
}

TOKENIZER = RegexpTokenizer(r"[a-z]+")
STEMMER = PorterStemmer()


def normalize(text: str) -> list[str]:
    return [STEMMER.stem(word) for word in TOKENIZER.tokenize(text.lower())]


def build_index(documents: dict[str, str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for doc_id, text in documents.items():
        for term in normalize(text):
            index.setdefault(term, set()).add(doc_id)
    return index


def boolean_search(
    query: str, index: dict[str, set[str]], all_docs: set[str]
) -> list[str]:
    """Parse expressions with precedence NOT > AND > OR."""
    if not query.strip() or not re.fullmatch(r"[A-Za-z()\s]+", query):
        raise ValueError("Use alphabetic terms, AND, OR, NOT and parentheses.")
    tokens = re.findall(r"[A-Za-z]+|[()]", query)
    position = 0

    def parse_primary() -> set[str]:
        nonlocal position
        if position >= len(tokens):
            raise ValueError("Expected a term or opening parenthesis.")
        token = tokens[position]
        position += 1
        if token == "(":
            result = parse_or()
            if position >= len(tokens) or tokens[position] != ")":
                raise ValueError("Missing closing parenthesis.")
            position += 1
            return result
        if token.upper() in {"AND", "OR", "NOT"} or token == ")":
            raise ValueError(f"Expected a term, found {token!r}.")
        return index.get(STEMMER.stem(token.lower()), set()).copy()

    def parse_not() -> set[str]:
        nonlocal position
        if position < len(tokens) and tokens[position].upper() == "NOT":
            position += 1
            return all_docs - parse_not()
        return parse_primary()

    def parse_and() -> set[str]:
        nonlocal position
        result = parse_not()
        while position < len(tokens) and tokens[position].upper() == "AND":
            position += 1
            result = result & parse_not()
        return result

    def parse_or() -> set[str]:
        nonlocal position
        result = parse_and()
        while position < len(tokens) and tokens[position].upper() == "OR":
            position += 1
            result = result | parse_and()
        return result

    result = parse_or()
    if position != len(tokens):
        raise ValueError(f"Unexpected token {tokens[position]!r}; check operators.")
    return sorted(result)


def main() -> None:
    print("=" * 78)
    print("BOOLEAN QUERY SEARCH ENGINE".center(78))
    print("Searching documents with AND, OR, NOT and parentheses".center(78))
    print("=" * 78)
    print("\nDOCUMENT COLLECTION (fictional educational examples)")
    print("-" * 78)
    for doc_id, text in DOCUMENTS.items():
        print(f"{doc_id}: {text}")

    index = build_index(DOCUMENTS)
    print("\nINVERTED INDEX (stem -> document IDs)")
    print("-" * 78)
    for term, doc_ids in sorted(index.items()):
        print(f"  {term:<16} : {', '.join(sorted(doc_ids))}")

    queries = [
        "hydraulic AND landing",
        "engine AND hydraulic",
        "engine OR avionics",
        "hydraulic AND NOT engine",
        "(engine OR landing) AND maintenance",
        "NOT hydraulic",
    ]
    print("\nBOOLEAN QUERY RESULTS")
    print("Precedence: NOT > AND > OR. Parentheses override precedence.")
    for number, query in enumerate(queries, start=1):
        matches = boolean_search(query, index, set(DOCUMENTS))
        print("\n" + "-" * 78)
        print(f"Query {number}: {query}")
        print(f"Matching documents ({len(matches)}): {', '.join(matches) or 'None'}")
        for doc_id in matches:
            print(fill(f"{doc_id}: {DOCUMENTS[doc_id]}", width=78,
                       initial_indent="  ", subsequent_indent="      "))
    print("\n" + "=" * 78)


if __name__ == "__main__":
    main()
