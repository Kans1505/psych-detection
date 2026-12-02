import os
import pytest
from src.preprocess import clean_text


def test_lowercases_text():
    assert clean_text("HELLO World") == clean_text("hello world")


def test_removes_urls():
    out = clean_text("check this https://example.com/page now")
    assert "http" not in out
    assert "example" not in out


def test_removes_stopwords():
    tokens = clean_text("this is the best of the days").split()
    assert "the" not in tokens
    assert "is" not in tokens
    assert "of" not in tokens


def test_keeps_meaningful_words():
    tokens = clean_text("I feel anxious about exams").split()
    assert "anxious" in tokens


def test_empty_input_returns_empty_string():
    assert clean_text("") == ""


def test_non_string_input_does_not_crash():
    assert isinstance(clean_text(12345), str)


def test_dataset_has_required_columns():
    path = "data/dataset.csv"
    if not os.path.exists(path):
        pytest.skip("data/dataset.csv not present (not committed)")
    import pandas as pd
    df = pd.read_csv(path, nrows=5)
    assert {"text", "label", "locked_split"}.issubset(df.columns)