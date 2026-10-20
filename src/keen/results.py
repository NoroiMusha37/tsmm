import re
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

_NAME = re.compile(r"[a-z0-9_]+")
_KEY = re.compile(r"[A-Za-z]+")
_MACRO = re.compile(r"\\newcommand\{\\kn([A-Za-z]+)\}")


def tex_number(x: float, digits: int) -> str:
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    power = int(exponent)
    if -3 <= power < 5:
        text = f"{x:.{max(digits - 1 - power, 0)}f}"
    else:
        text = rf"{mantissa}\cdot 10^{{{power}}}"
    return text.replace(".", "{,}")


def write_numbers(name: str, values: dict[str, str], root: Path = RESULTS_DIR) -> Path:
    if not _NAME.fullmatch(name):
        raise ValueError(f"invalid fragment name: {name!r}")
    bad = [key for key in values if not _KEY.fullmatch(key)]
    if bad:
        raise ValueError(f"macro keys must be letters only: {bad}")
    fragments_dir = root / "numbers"
    fragments = {path.stem: path.read_text(encoding="utf-8") for path in fragments_dir.glob("*.tex")}
    fragments[name] = "".join(rf"\newcommand{{\kn{key}}}{{{value}}}" + "\n" for key, value in sorted(values.items()))
    owners: dict[str, str] = {}
    for fragment, text in sorted(fragments.items()):
        for key in _MACRO.findall(text):
            if key in owners:
                raise ValueError(rf"macro \kn{key} defined in {owners[key]} and {fragment}")
            owners[key] = fragment
    fragments_dir.mkdir(parents=True, exist_ok=True)
    (fragments_dir / f"{name}.tex").write_text(fragments[name], encoding="utf-8", newline="\n")
    target = root / "numbers.tex"
    target.write_text("".join(text for _, text in sorted(fragments.items())), encoding="utf-8", newline="\n")
    return target
