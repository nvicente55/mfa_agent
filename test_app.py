import os

import pandas as pd

os.environ.setdefault("GROQ_API_KEY", "test-key")

from app import has_numeric_budget, parse_tables, pick_budget_table


def test_parse_tables_reads_exportation_data():
    html = """
    <input name="exportationData[0].description" value="Health">
    <input name="exportationData[0].original" value="100">
    <input name="exportationData[0].actual" value="75">
    <input name="exportationData[1].description" value="Education">
    <input name="exportationData[1].original" value="200">
    <input name="exportationData[1].actual" value="150">
    """

    tables = parse_tables(html)

    assert len(tables) == 1
    assert tables[0]["description"].tolist() == ["Health", "Education"]
    assert tables[0]["actual"].tolist() == [75, 150]


def test_pick_budget_table_selects_numeric_table():
    ministry_table = pd.DataFrame({"description": ["Health", "Education"]})
    budget_table = pd.DataFrame({"description": ["Health", "Education"], "original": [100, 200], "actual": [75, 150]})

    result = pick_budget_table([ministry_table, budget_table])

    assert result is budget_table


def test_has_numeric_budget_requires_at_least_two_numeric_values():
    assert has_numeric_budget(pd.DataFrame({"original": ["100", "200"], "actual": ["75", "150"]}))
    assert not has_numeric_budget(pd.DataFrame({"description": ["Health", "Education"]}))
