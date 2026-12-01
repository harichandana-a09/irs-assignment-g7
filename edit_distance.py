"""Transform one word into another using Levenshtein edit distance."""

import sys
from textwrap import fill

from nltk import edit_distance as nltk_edit_distance

VOCABULARY = [
    "aircraft", "avionics", "engine", "flight", "fuel", "gear", "hydraulic",
    "inspection", "landing", "maintenance", "pilot", "runway", "takeoff",
    "turbine",
]


def build_table(source: str, target: str) -> list[list[int]]:
    """Dynamic programming table; insert, delete and replace each cost 1."""
    rows, cols = len(source) + 1, len(target) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (source[i - 1] != target[j - 1]),
            )
    return table


def transformation_steps(
    source: str, target: str, table: list[list[int]]
) -> list[tuple[str, str]]:
    """Backtrack through the table and replay one optimal edit sequence."""
    path: list[tuple[str, str]] = []
    i, j = len(source), len(target)
    while i or j:
        if i and j and source[i - 1] == target[j - 1]:
            path.append(("match", source[i - 1]))
            i, j = i - 1, j - 1
        elif i and j and table[i][j] == table[i - 1][j - 1] + 1:
            path.append(("replace", target[j - 1]))
            i, j = i - 1, j - 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            path.append(("delete", source[i - 1]))
            i -= 1
        else:
            path.append(("insert", target[j - 1]))
            j -= 1

    characters = list(source)
    cursor = 0
    steps: list[tuple[str, str]] = []
    for action, letter in reversed(path):
        if action == "match":
            cursor += 1
            continue
        if action == "replace":
            description = f"Replace '{characters[cursor]}' with '{letter}'"
            characters[cursor] = letter
            cursor += 1
        elif action == "delete":
            description = f"Delete '{characters[cursor]}'"
            del characters[cursor]
        else:
            description = f"Insert '{letter}'"
            characters.insert(cursor, letter)
            cursor += 1
        steps.append((description, "".join(characters)))
    return steps


def print_table(source: str, target: str, table: list[list[int]]) -> None:
    print("      " + "".join(f"{c:>3}" for c in " " + target))
    for i, row in enumerate(table):
        label = " " if i == 0 else source[i - 1]
        print(f"  {label:>2}  " + "".join(f"{value:>3}" for value in row))


def main() -> None:
    source = sys.argv[1].lower() if len(sys.argv) > 2 else "hydrolics"
    target = sys.argv[2].lower() if len(sys.argv) > 2 else "hydraulic"
    for word in (source, target):
        if not word.isalpha():
            raise SystemExit("Both words must contain letters only.")

    table = build_table(source, target)
    distance = table[-1][-1]
    steps = transformation_steps(source, target, table)
    assert distance == nltk_edit_distance(source, target) == len(steps)

    print("=" * 78)
    print("EDIT DISTANCE WORD TRANSFORMER".center(78))
    print("Transforming one word into another with minimum edits".center(78))
    print("=" * 78)
    print(f"\nSource word : {source}")
    print(f"Target word : {target}")
    print("Operations  : insert = 1, delete = 1, replace = 1, match = 0")

    print("\nDISTANCE TABLE (rows = source, columns = target)")
    print("-" * 78)
    print_table(source, target, table)
    print(f"\nMinimum edit distance = {distance}")
    print(f"NLTK edit_distance()  = {nltk_edit_distance(source, target)}  (verified)")

    print("\nTRANSFORMATION STEPS")
    print("-" * 78)
    print(f"  Start : {source}")
    for number, (operation, result) in enumerate(steps, start=1):
        print(f"  {number:>2}. {operation:<22} -> {result}")
    print(f"  Final : {target}")
    counts = {name: sum(step.startswith(name) for step, _ in steps)
              for name in ("Insert", "Delete", "Replace")}
    print(f"\n  Insertions: {counts['Insert']}   Deletions: {counts['Delete']}"
          f"   Replacements: {counts['Replace']}   Total: {distance}")

    print("\nOTHER SPELLING CORRECTIONS")
    print("-" * 78)
    print(f"  {'Misspelled':<14}{'Correct term':<16}{'Distance':<10}Operations")
    for wrong, right in [("enjine", "engine"), ("landin", "landing"),
                         ("fuell", "fuel"), ("mantnance", "maintenance"),
                         ("flihgt", "flight")]:
        wrong_steps = transformation_steps(wrong, right, build_table(wrong, right))
        operations = "; ".join(step for step, _ in wrong_steps)
        print(fill(f"{wrong:<14}{right:<16}{len(wrong_steps):<10}{operations}",
                   width=78, initial_indent="  ", subsequent_indent=" " * 40))

    print("\nNEAREST VOCABULARY TERMS TO THE SOURCE WORD (spelling suggestion)")
    print("-" * 78)
    ranked = sorted(VOCABULARY, key=lambda term: (nltk_edit_distance(source, term), term))
    for term in ranked[:3]:
        print(f"  {term:<14} distance {nltk_edit_distance(source, term)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
