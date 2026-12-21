import os

import pandas as pd

os.environ.setdefault("GROQ_API_KEY", "test-key")

from app import (  # noqa: E402
    has_numeric_budget,
    looks_like_detail_view,
    parse_tables,
    pick_budget_table,
)


def test_parse_tables_reads_exportation_data():
    html = """
    <input name="exportationData[0].description" value="Health">
    <input name="exportationData[0].original" value="1000">
    <input name="exportationData[0].execution" value="0.25">
    <input name="exportationData[1].description" value="Education">
    <input name="exportationData[1].original" value="2000">
    <input name="exportationData[1].execution" value="0.50">
    """

    tables = parse_tables(html)

    assert len(tables) == 1
    assert tables[0]["description"].tolist() == ["Health", "Education"]
    assert tables[0]["original"].tolist() == [1000, 2000]
    assert tables[0]["execution_pct"].tolist() == [25.0, 50.0]


def test_pick_budget_table_chooses_table_with_numeric_values():
    text_only = pd.DataFrame({"description": ["A", "B"]})
    numeric = pd.DataFrame({"description": ["A", "B"], "amount": [10, 20]})

    assert pick_budget_table([text_only, numeric]).equals(numeric)
    assert pick_budget_table([text_only]) is None


def test_has_numeric_budget_accepts_numeric_and_numeric_text_columns():
    numeric = pd.DataFrame({"amount": [10, 20], "actual": [5, 15]})
    numeric_text = pd.DataFrame({"description": ["A", "B"], "amount": ["10", "20"]})

    assert has_numeric_budget(numeric)
    assert has_numeric_budget(numeric_text)
    assert not has_numeric_budget(None)
    assert not has_numeric_budget(pd.DataFrame())


def test_looks_like_detail_view_recognizes_appcat():
    df = pd.DataFrame({"description": ["Personnel", "Goods"], "actual": [10, 20]})

    assert looks_like_detail_view(
        df, "appropriation categories", "APPCAT", "APPCAT"
    )


def test_looks_like_detail_view_rejects_long_ministry_list():
    df = pd.DataFrame(
        {
            "description": [
                f"Ministry {number}" for number in range(1, 16)
            ]
        }
    )

    assert not looks_like_detail_view(
        df, "Ministry list", "MINISTRY", "APPCAT"
    )
