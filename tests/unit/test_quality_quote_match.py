"""Citation du juge qualité : tolérance aux numéros de renvoi des PDF, sans affaiblir la comparaison des nombres."""
import pytest

from slrresearch.quality.stage import _quote_in_text

CHUNK = ("The secondary analysis used Choice questions.22 We adapted the prompts from our previous\n"
         "study10 to assess study design, population, intervention, and comparator together.")


def test_exact_quote_is_found():
    assert _quote_in_text("We adapted the prompts from our previous study10 to assess study design", CHUNK)


def test_footnote_number_after_punctuation_is_ignored():
    """Cas réel : le PDF contient « questions.22 We » et le juge a recopié « questions. We »."""
    assert _quote_in_text("The secondary analysis used Choice questions. We adapted the prompts from our previous "
                          "study10 to assess study design", CHUNK)
    assert _quote_in_text("Choice questions.22 We adapted the prompts", CHUNK)          # la copie exacte reste acceptée


def test_altered_numbers_are_still_refused():
    chunk = "The model reached an accuracy of 5.12 seconds per record, and 0.89 sensitivity."
    assert _quote_in_text("reached an accuracy of 5.12 seconds per record", chunk)
    assert not _quote_in_text("reached an accuracy of 5.13 seconds per record", chunk)
    assert not _quote_in_text("and 0.98 sensitivity", chunk)


def test_invented_text_is_still_refused():
    assert not _quote_in_text("We adapted the prompts from a different study to assess risk of bias", CHUNK)
    assert not _quote_in_text("The secondary analysis used Choice questions. They were validated by experts.", CHUNK)