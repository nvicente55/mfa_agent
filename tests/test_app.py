import pandas as pd

import app


def test_parse_tables_reads_exportation_data_and_calculates_execution_pct():
    html = """
    <input name="exportationData[0].description" value="Salaries" />
    <input name="exportationData[0].original" value="100" />
    <input name="exportationData[0].execution" value="0.927" />
    <input name="exportationData[1].description" value="Goods" />
    <input name="exportationData[1].original" value="50" />
    <input name="exportationData[1].execution" value="0.5" />
    """

    tables = app.parse_tables(html)

    assert len(tables) == 1
    frame = tables[0]
    assert frame["description"].tolist() == ["Salaries", "Goods"]
    assert frame["original"].tolist() == [100.0, 50.0]
    assert frame["execution_pct"].tolist() == [92.7, 50.0]


def test_parse_tables_reads_html_table_fallback():
    html = """
    <table>
      <tr><th>Name</th><th>Amount</th></tr>
      <tr><td>Health</td><td>100</td></tr>
      <tr><td>Education</td><td>250</td></tr>
    </table>
    """

    tables = app.parse_tables(html)

    assert len(tables) == 1
    assert tables[0].shape == (2, 2)


def test_pick_budget_table_prefers_table_with_numeric_columns():
    ministry_table = pd.DataFrame({"description": ["Health", "Education"]})
    budget_table = pd.DataFrame(
        {"description": ["Salaries", "Goods"], "original": [100.0, 50.0]}
    )

    picked = app.pick_budget_table([ministry_table, budget_table])

    assert picked is budget_table


def test_has_numeric_budget_rejects_descriptive_table():
    descriptive = pd.DataFrame(
        {"description": ["Ministry of Health", "Ministry of Education"]}
    )

    assert not app.has_numeric_budget(descriptive)


def test_has_numeric_budget_accepts_repeated_numeric_values():
    budget = pd.DataFrame({"amount": ["100", "250"], "category": ["A", "B"]})

    assert app.has_numeric_budget(budget)


def test_looks_like_detail_view_recognizes_appcat_column():
    frame = pd.DataFrame({"description": ["Salaries", "Goods"]})

    assert app.looks_like_detail_view(
        frame,
        "Budget information",
        "APPCAT",
        "APPCAT",
    )


def test_looks_like_detail_view_rejects_long_ministry_list():
    labels = [f"Ministry of Department {index}" for index in range(20)]
    frame = pd.DataFrame({"description": labels})

    assert not app.looks_like_detail_view(
        frame,
        " ".join(labels),
        "MINISTRY",
        "APPCAT",
    )
