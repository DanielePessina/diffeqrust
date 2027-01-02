"""The skill for coding agents, skills/diffeqrust: its programs run, its links lead somewhere, and it names every method and option."""
import re
from dataclasses import fields
from pathlib import Path

import pytest
from test_examples_page import check, printed
from test_links import ROOT, headings

import diffeqrust
from diffeqrust.solvers import ALL, Auto

SKILL = ROOT / "skills" / "diffeqrust"
PAGES = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]
SITE = "https://danielepessina.github.io/diffeqrust/"


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_programs(page):
    """In order, as they go on from each other."""
    if page.stem == "derivatives":
        pytest.importorskip("jax"), pytest.importorskip("torch")
    text, names = page.read_text(), {"__name__": "example"}
    for program in re.findall(r"(?s)```python\n(.*?)```", text):
        check(program, printed(text).get(program, ""), names)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_links(page):
    """A link to the web is checked as one to the Markdown file that the page is made from."""
    for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
        path, _, heading = link.partition("#")
        file = ROOT / "docs" / path.removeprefix(SITE).replace(".html", ".md") if path.startswith(SITE) else page.parent / path
        assert file.exists() and (not heading or heading in headings(file)), link


def test_every_method_and_option_is_named():
    page = (SKILL / "references" / "solvers.md").read_text()
    methods = (*ALL, Auto)
    names = {method.__name__ for method in methods} | {field.name for method in methods for field in fields(method)}
    assert [name for name in sorted(names) if f"`{name}`" not in page] == []


def test_every_public_name_is_in_the_skill():
    text = "".join(page.read_text() for page in PAGES)
    init = Path(diffeqrust.__file__).read_text()
    public = re.findall(r"\b\w+\b", " ".join(re.findall(r"(?ms)^from \S+ import (\([^)]*\)|[^\n]*)", init)))
    assert public and [name for name in public if not re.search(rf"\b{name}\b", text)] == []
