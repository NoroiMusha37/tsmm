from pathlib import Path

import pytest

from keen.results import tex_number, write_numbers


@pytest.mark.parametrize(
    ("x", "digits", "expected"),
    [
        (0.165, 3, "0{,}165"),
        (0.165, 4, "0{,}1650"),
        (-0.0065, 2, "-0{,}0065"),
        (20.0, 2, "20"),
        (3.0, 1, "3"),
        (1.9230769e-4, 4, r"1{,}923\cdot 10^{-4}"),
        (180122.0, 3, r"1{,}80\cdot 10^{5}"),
    ],
)
def test_tex_number(x: float, digits: int, expected: str) -> None:
    assert tex_number(x, digits) == expected


def test_write_numbers_merges_fragments(tmp_path: Path) -> None:
    write_numbers("b_part", {"Beta": "2"}, root=tmp_path)
    target = write_numbers("a_part", {"Alpha": "1"}, root=tmp_path)
    assert target.read_text(encoding="utf-8") == "\\newcommand{\\knAlpha}{1}\n\\newcommand{\\knBeta}{2}\n"


def test_write_numbers_overwrites_own_fragment(tmp_path: Path) -> None:
    write_numbers("part", {"Alpha": "1"}, root=tmp_path)
    target = write_numbers("part", {"Alpha": "3"}, root=tmp_path)
    assert target.read_text(encoding="utf-8") == "\\newcommand{\\knAlpha}{3}\n"


def test_write_numbers_rejects_duplicates_without_writing(tmp_path: Path) -> None:
    target = write_numbers("first", {"Alpha": "1"}, root=tmp_path)
    with pytest.raises(ValueError, match="knAlpha"):
        write_numbers("second", {"Alpha": "2"}, root=tmp_path)
    assert not (tmp_path / "numbers" / "second.tex").exists()
    assert target.read_text(encoding="utf-8") == "\\newcommand{\\knAlpha}{1}\n"


@pytest.mark.parametrize(("name", "values"), [("Bad-Name", {"Alpha": "1"}), ("ok", {"alpha1": "1"})])
def test_write_numbers_rejects_invalid_names(tmp_path: Path, name: str, values: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        write_numbers(name, values, root=tmp_path)
