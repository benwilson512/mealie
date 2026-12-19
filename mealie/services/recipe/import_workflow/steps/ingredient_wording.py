"""
A deterministic check that a parsed ingredient line still shows every word that was written.

The parser may normalize a line ("chilli" becomes "chili", "2 dozen" becomes 24), but it sometimes
drops a word that mattered: a container that didn't become the unit ("8 cardamom pods" shown as
"8 cardamom") or a product named only in an aside ("hot chili paste (such as sambal oelek)" shown
as "hot chili paste"). `missing_words` finds the written words that appear nowhere in what the page
will display, so the caller can add them back to the note.
"""

import re
import unicodedata
from collections.abc import Iterable
from difflib import SequenceMatcher

SIMILARITY = 0.8
"""Words this close count as the same, so typo fixes and spelling variants aren't reported"""

MIN_LENGTH = 3
"""Shorter words ("a", "of", "oz", "de") are ignored: they are almost never what a line is about"""

IGNORED_WORDS = frozenset(
    # articles, conjunctions and prepositions
    "the and nor for with into from onto per each such about plus than then also some any your"
    " approximately approx around"
    # quantities, which become the number
    " one two three four five six seven eight nine ten eleven twelve dozen half halves quarter quarters"
    " third thirds couple few several single double"
    # the same in a few other languages
    " del los las les des une und der die das mit von con".split()
)

ABBREVIATIONS = {"lb": "pound", "lbs": "pound", "med": "medium", "doz": "dozen"}
"""Abbreviations that aren't the leading letters of the word they stand for"""

VOWELS = frozenset("aeiouy")

_WORD = re.compile(r"[^\W\d_]+")


def _fold(text: str) -> str:
    """Case- and accent-insensitive form of a word"""

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _forms(word: str) -> set[str]:
    """The word and its possible singulars ("leaves" gives "leaf", "berries" gives "berry")"""

    forms = {word}
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        forms.add(word[:-1])
        if word.endswith("es"):
            forms.add(word[:-2])
        if word.endswith("ies"):
            forms.add(word[:-3] + "y")
        if word.endswith("ves"):
            forms.update((word[:-3] + "f", word[:-3] + "fe"))
    return forms


def _is_abbreviation_of(short: str, word: str) -> bool:
    """'tbsp' of 'tablespoon', 'pkg' of 'package': the same first letter, then the rest in order.

    Only for words with no vowel after the first letter, so a real word like "pod" isn't taken
    for an abbreviation of "powdered".
    """

    if len(short) >= len(word) or short[0] != word[0] or VOWELS & set(short[1:]):
        return False
    rest = iter(word[1:])
    return all(letter in rest for letter in short[1:])


def words(text: str | None) -> list[str]:
    """The words of the text, letters only, in order, as written"""

    return _WORD.findall(text or "")


def missing_words(original: str, displayed: Iterable[str | None]) -> list[str]:
    """The words of `original`, as written and in order, that `displayed` doesn't show.

    Numbers, short words, quantity words and a few function words are never reported. A word counts
    as shown when it is close to a displayed word, either one's singular, or is its abbreviation.
    """

    shown: set[str] = set()
    for text in displayed:
        for word in words(text):
            shown |= _forms(_fold(word))

    missing: list[str] = []
    reported: set[str] = set()
    for word in words(original):
        folded = _fold(word)
        if len(folded) < MIN_LENGTH or folded in IGNORED_WORDS or folded in reported:
            continue

        expanded = ABBREVIATIONS.get(folded)
        if expanded and expanded in shown:
            continue

        if any(
            form == candidate
            or SequenceMatcher(None, form, candidate).ratio() >= SIMILARITY
            or _is_abbreviation_of(form, candidate)
            for form in _forms(folded)
            for candidate in shown
        ):
            continue

        reported.add(folded)
        missing.append(word)

    return missing
