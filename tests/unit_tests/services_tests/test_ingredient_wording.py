import pytest

from mealie.services.recipe.import_workflow.steps.ingredient_wording import missing_words


@pytest.mark.parametrize(
    "line, displayed, missing",
    [
        # a container or count that didn't become the unit
        ("8 cardamom pods", ["cardamom"], ["pods"]),
        ("4 packets powdered gelatin", ["gelatin", "powdered"], ["packets"]),
        ("2 bundles asparagus", ["asparagus"], ["bundles"]),
        ("3 1/2 inches English cucumber", ["English cucumber"], ["inches"]),
        ("Squirt of olive oil", ["olive oil"], ["Squirt"]),
        # a container that became the wrong unit: one letter or two off is not the same word
        ("8 cardamom pods", ["pound", "pounds", "lb", "lbs", "cardamom"], ["pods"]),
        ("Squirt of olive oil", ["quart", "quarts", "qt", "olive oil"], ["Squirt"]),
        ("4 packets powdered gelatin", ["pack", "packs", "gelatin", "powdered"], ["packets"]),
        # a product named only in an aside
        (
            "3 Tbsp. hot chili paste (such as sambal oelek)",
            ["tablespoon", "tbsp", "hot chili paste"],
            ["sambal", "oelek"],
        ),
        # each missing word once, in the order written
        ("1 cup Greek yogurt or Greek-style yogurt", ["cup", "yogurt"], ["Greek", "style"]),
    ],
)
def test_words_the_parse_left_out_are_found(line: str, displayed: list[str], missing: list[str]):
    assert missing_words(line, displayed) == missing


@pytest.mark.parametrize(
    "line, displayed",
    [
        # typo fixes and spelling variants
        ("2 tbsp cocao powder", ["tablespoon", "cocoa powder"]),
        ("1 red chilli, sliced", ["red chili", "sliced"]),
        # quantity words become the number
        ("2 dozen eggs", ["egg"]),
        ("half a lemon", ["lemon"]),
        # plurals, abbreviations and accents
        ("2 bay leaves", ["bay leaf"]),
        ("3 fresh berries", ["berry", "fresh"]),
        ("1 pkg cream cheese", ["package", "cream cheese"]),
        ("2 Tbsp. butter", ["tablespoon", "butter"]),
        ("2 lbs ground beef", ["pound", "ground beef"]),
        ("1 med onion", ["onion", "medium"]),
        ("1 cup crème fraîche", ["cup", "creme fraiche"]),
        ("1 cup crème fraîche", ["cup", "crème fraîche"]),
        ("1 tsp cardamon", ["teaspoon", "cardamom"]),
        ("2 cups whisky", ["cup", "whiskey"]),
        ("1 tsp cinammon", ["teaspoon", "cinnamon"]),
        # numbers, short words and function words
        ("1 (14 oz) can of tomatoes, about 400g", ["can", "tomatoes"]),
        ("salt and pepper", ["salt", "pepper"]),
        # nothing displayed is missing nothing written
        ("", ["anything"]),
    ],
)
def test_normalized_wording_is_not_reported(line: str, displayed: list[str]):
    assert missing_words(line, displayed) == []


def test_a_real_word_is_not_taken_for_an_abbreviation():
    # "pod" has the letters of "powdered" in order, but it is a word, not an abbreviation
    assert missing_words("2 cardamom pods", ["cardamom", "powdered"]) == ["pods"]


def test_nothing_displayed_reports_every_word():
    assert missing_words("2 cups flour", [None, ""]) == ["cups", "flour"]


@pytest.mark.parametrize(
    "word, displayed",
    [
        ("pods", "pound"),
        ("pods", "pounds"),
        ("pod", "pound"),
        ("squirt", "quart"),
        ("squirts", "quarts"),
    ],
)
def test_a_different_unit_does_not_show_the_word(word: str, displayed: str):
    # the AI parser once saved "8 cardamom pods" as 8 pounds and "squirt" as a quart
    assert missing_words(f"8 {word}", [displayed]) == [word]


def test_short_words_must_match_exactly():
    # one changed letter makes a different short word, so it is reported
    assert missing_words("2 limes", ["lima bean"]) == ["limes"]
    assert missing_words("1 pod", ["pot"]) == ["pod"]
    # a typo in a five- or six-letter word still isn't
    assert missing_words("1 tbsp cocao powder", ["cocoa", "powder", "tablespoon"]) == []
