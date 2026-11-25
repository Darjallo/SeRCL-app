"""
Tests for reading uploaded files (src.customtools.file2df).

Each test builds a tiny file in memory, the way Streamlit hands an uploaded
file to the app: the file's bytes plus its name.
"""

import io

import pytest

import src.customtools as ct


def make_upload(text, name):
    """
    Imitate a file uploaded through Streamlit.

    Args:
        text (str): The file's content.
        name (str): The file name; its extension decides how it is read.

    Returns:
        io.BytesIO: The content as bytes, with a .name attribute.
    """
    file = io.BytesIO(text.encode("utf-8"))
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
