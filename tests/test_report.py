import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MACRO = re.compile(r"\\kn([A-Za-z]+)")
FIGURE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def latex_sources() -> list[Path]:
    return sorted((ROOT / "report").rglob("*.tex")) + sorted((ROOT / "slides").rglob("*.tex"))


def test_every_number_macro_is_defined() -> None:
    defined = set(MACRO.findall((ROOT / "results" / "numbers.tex").read_text(encoding="utf-8")))
    used = {name for path in latex_sources() for name in MACRO.findall(path.read_text(encoding="utf-8"))}
    assert used <= defined, sorted(used - defined)


def test_sources_have_no_control_characters() -> None:
    for path in latex_sources() + [ROOT / "results" / "numbers.tex"]:
        text = path.read_text(encoding="utf-8")
        assert not any(ord(ch) < 32 and ch not in "\n\t" for ch in text), path


def test_every_included_figure_exists() -> None:
    included = {name for path in latex_sources() for name in FIGURE.findall(path.read_text(encoding="utf-8"))}
    missing = [name for name in included if not (ROOT / "figures" / f"{name}.pdf").exists()]
    assert not missing, missing
