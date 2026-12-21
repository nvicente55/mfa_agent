import os

os.environ.setdefault("GROQ_API_KEY", "test-key")

import pandas as pd

from app import has_numeric_budget, looks_like_detail_view, parse_tables


def test_parse_tables_reads_exportation_data():
    html = """
    <html><body>
      <input name="exportationData[0].description" value="Foreign Affairs">
      <input name="exportationData[0].original" value="100">
      <input name="exportationData[0].actual" value="75">
      <input name="exportationData[1].description" value="Cooperation">
      <input name="exportationData[1].original" value="200">
      <input name="exportationData[1].actual" value="150">
    </body></html>
    """

    tables = parse_tables(html)

    assert len(tables) == 1
    assert tables[0]["description"].tolist() == ["Foreign Affairs", "Cooperation"]
    assert tables[0]["original"].tolist() == [100, 200]
    assert has_numeric_budget(tables[0])


def test_has_numeric_budget_rejects_empty_and_text_tables():
    assert not has_numeric_budget(None)
    assert not has_numeric_budget(pd.DataFrame())
    assert not has_numeric_budget(pd.DataFrame({"description": ["A", "B"]}))


def test_looks_like_detail_view_recognizes_appcat():
    df = pd.DataFrame({"description": ["Personnel", "Goods"]})

    assert looks_like_detail_view(df, "APPCAT table", "APPCAT", "APPCAT")
