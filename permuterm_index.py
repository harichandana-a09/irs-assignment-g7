"""Permuterm index for wildcard word search."""

import sys
from textwrap import fill

VOCABULARY = [
    "aircraft", "avionics", "engine", "flight", "fuel", "gear", "hydraulic",
    "inspection", "landing", "maintenance", "pilot", "runway", "takeoff",
    "turbine",
]


def permuterm_rotations(word: str) -> list[str]:
    """Append the end marker '$' and return every cyclic rotation."""
    if not word or not word.isalpha():
        raise ValueError("Enter a single word containing letters only.")
    marked = word.lower() + "$"
    return [marked[i:] + marked[:i] for i in range(len(marked))]


def build_permuterm_index(vocabulary: list[str]) -> dict[str, str]:
    """Map every rotation to the original vocabulary word."""
    index: dict[str, str] = {}
    for word in vocabulary:
        for rotation in permuterm_rotations(word):
            index[rotation] = word
    return index


def wildcard_search(query: str, index: dict[str, str]) -> list[str]:
    """Rotate X*Y to Y$X and prefix-match it against the permuterm index."""
    if query.count("*") != 1:
        raise ValueError("Use exactly one '*' wildcard, for example hyd*ic.")
    prefix, suffix = query.lower().split("*")
    rotated_query = suffix + "$" + prefix
    return sorted({word for rotation, word in index.items()
                   if rotation.startswith(rotated_query)})


def main() -> None:
    word = sys.argv[1] if len(sys.argv) > 1 else "hydraulic"
    rotations = permuterm_rotations(word)

    print("=" * 78)
    print("PERMUTERM INDEX GENERATOR".center(78))
    print("Cyclic rotations for wildcard query matching".center(78))
    print("=" * 78)

    print(f"\nGIVEN WORD: {word.lower()}")
    print(f"Word with end marker: {word.lower()}$")
    print("-" * 78)
    print(f"{'No.':<6}{'Permuterm (rotation)':<28}Original word")
    print("-" * 78)
    for number, rotation in enumerate(rotations, start=1):
        print(f"{number:<6}{rotation:<28}{word.lower()}")
    print(f"\nTotal rotations: {len(rotations)}  (word length {len(word)} + 1)")

    index = build_permuterm_index(VOCABULARY)
    print("\nWILDCARD SEARCH USING THE PERMUTERM INDEX")
    print("Query X*Y is rotated to Y$X, then matched as a prefix.")
    print("-" * 78)
    print(f"{'Query':<12}{'Rotated query':<18}Matching words")
    print("-" * 78)
    for query in ["hyd*", "*ing", "en*ne", "*ine", "f*t", "*gear"]:
        prefix, suffix = query.split("*")
        matches = wildcard_search(query, index)
        print(f"{query:<12}{suffix + '$' + prefix:<18}{', '.join(matches) or 'None'}")

    print("\n" + fill("Vocabulary: " + ", ".join(VOCABULARY), width=78,
                      subsequent_indent="  "))
    print("=" * 78)


if __name__ == "__main__":
    main()
