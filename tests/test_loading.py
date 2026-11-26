"""
Tests for reading uploaded files (src.customtools.file2df).

Each test builds a tiny file in memory, the way Streamlit hands an uploaded
file to the app: the file's bytes plus its name.
"""

import io

import pytest
from openpyxl import Workbook

import src.customtools as ct


def make_upload(text, name, encoding="utf-8"):
    """
    Imitate a file uploaded through Streamlit.

    Args:
        text (str): The file's content.
        name (str): The file name; its extension decides how it is read.
        encoding (str): How the text is stored as bytes.

    Returns:
        io.BytesIO: The content as bytes, with a .name attribute.
    """
    file = io.BytesIO(text.encode(encoding))
    file.name = name
    return file


def make_excel_upload(rows, name="data.xlsx"):
    """
    Imitate an uploaded Excel file.

    Args:
        rows (list of lists): Cell values, one list per row; None = empty cell.
        name (str): The file name.

    Returns:
        io.BytesIO: The .xlsx file as bytes, with a .name attribute.
    """
    workbook = Workbook()
    for row in rows:
        workbook.active.append(row)
    file = io.BytesIO()
    workbook.save(file)
    file.seek(0)
    file.name = name
    return file


TABLE = [["Sample", "Group", "1.0", "1.1"],
         ["A1", "A", "0.5", "2.5"],
         ["B1", "B", "1.5", "3.5"]]


@pytest.mark.parametrize("separator", [",", "\t", ";"], ids=["comma", "tab", "semicolon"])
@pytest.mark.parametrize("file_name", ["data.csv", "data.txt"])
def test_text_files_split_into_columns(separator, file_name):
    """.csv and .txt files are split correctly, whatever the separator."""
    text = "\n".join(separator.join(row) for row in TABLE) + "\n"

    df = ct.file2df(make_upload(text, file_name))

    assert list(df.columns) == ["Sample", "Group", "1.0", "1.1"]
    assert df["1.1"].tolist() == [2.5, 3.5]


def test_unsupported_file_type_gives_clear_error():
    """A file that is not .csv, .txt or .xlsx raises an error that says so."""
    with pytest.raises(ValueError, match="Unsupported file type"):
        ct.file2df(make_upload("some text", "data.pdf"))


def test_damaged_excel_file_raises_error():
    """
    A file that cannot be read raises an error.

    Before, the error was only printed to the console and an empty table
    was returned, so the app silently showed nothing.
    """
    with pytest.raises(Exception):
        ct.file2df(make_upload("this is not an Excel file", "data.xlsx"))


def test_german_semicolon_file_with_decimal_commas():
    """
    A typical German export: semicolons between columns, commas in numbers.

    The commas inside the numbers must not be mistaken for separators.
    """
    text = "Sample;Group;9,000;8,856\nA1;A;0,5;2,5\nB1;B;1,5;3,5\n"

    df = ct.file2df(make_upload(text, "data.csv"))
    values = ct.german_df_processing(df[["9,000", "8,856"]])

    assert list(df.columns) == ["Sample", "Group", "9,000", "8,856"]
    assert values["8,856"].tolist() == [2.5, 3.5]


# --- Empty rows and columns (To-Do 3.1) ------------------------------------

def test_excel_empty_rows_and_columns_are_ignored():
    """
    An empty column (here between "Group" and the measurements) and an
    empty row used to be read as data; the noise filter then failed with
    "Input contains NaN".
    """
    upload = make_excel_upload([
        ["Sample", "Group", None, 9.0, 8.5],
        ["S1", "A", None, 1.0, 2.0],
        [None, None, None, None, None],          # empty row
        ["S2", "B", None, 3.0, 4.0],
    ])

    df = ct.file2df(upload)

    assert list(df.columns) == ["Sample", "Group", 9.0, 8.5]
    assert df["Sample"].tolist() == ["S1", "S2"]
    assert df.index.tolist() == [0, 1]
    ct.noise_filter(df.iloc[:, 2:], 0)            # no longer fails


def test_rows_with_only_spaces_count_as_empty():
    """A row whose cells contain only spaces is treated as empty, too."""
    upload = make_excel_upload([
        ["Sample", "v1"],
        ["S1", 1.0],
        [" ", "  "],
        ["S2", 2.0],
    ])

    assert ct.file2df(upload)["Sample"].tolist() == ["S1", "S2"]


def test_csv_trailing_separators_make_no_extra_column():
    """Lines ending in a separator ("a;b;") used to add an empty column."""
    text = "Sample;v1;v2;\nS1;1;2;\nS2;3;4;\n"

    df = ct.file2df(make_upload(text, "data.csv"))

    assert list(df.columns) == ["Sample", "v1", "v2"]


def test_partly_empty_rows_are_kept():
    """Only completely empty rows are removed; a row with one value stays."""
    upload = make_excel_upload([
        ["Sample", "v1", "v2"],
        ["S1", 1.0, None],
    ])

    assert len(ct.file2df(upload)) == 1


# --- German characters (To-Do 3.2) -----------------------------------------

GERMAN_TEXT = "Probe;Herkunft;9,000\nWeißwein_1;Müllheim;0,5\n"


@pytest.mark.parametrize("encoding", ["cp1252", "utf-8", "utf-8-sig"],
                         ids=["Excel CSV (Windows-1252)", "UTF-8", "Excel CSV UTF-8 (BOM)"])
def test_german_characters_in_csv(encoding):
    """ä, ö, ü, ß are read correctly whichever way Excel saved the CSV file."""
    df = ct.file2df(make_upload(GERMAN_TEXT, "daten.csv", encoding=encoding))

    assert list(df.columns) == ["Probe", "Herkunft", "9,000"]
    assert df.iloc[0, 0] == "Weißwein_1"
    assert df.iloc[0, 1] == "Müllheim"
