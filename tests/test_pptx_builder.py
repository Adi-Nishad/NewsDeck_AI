from datetime import date

import pytest
from pptx import Presentation

from app.agents.state import (
    CheckedBullet,
    CheckedSection,
    DeckOutline,
    FlaggedClaim,
    SectionPlan,
    Verdict,
)
from app.output.layout import FAILED_TEXT, build_layout, key_figure
from app.output.pptx_builder import build_pptx
from app.output.report_builder import render_report
from tests.factories import FROM, TO, make_chunk


def bullet(text, *chunk_ids, verdict=Verdict.SUPPORTED):
    return CheckedBullet(text=text, chunk_ids=list(chunk_ids), verdict=verdict, reason="Because.")


def make_state(**overrides):
    titles = ["Alpha", "Beta", "Gamma"]
    state = {
        "topic": "testing",
        "date_from": FROM,
        "date_to": TO,
        "outline": DeckOutline(
            title="A deck about testing",
            sections=[SectionPlan(title=t, question="?", search_query="q") for t in titles],
        ),
        "retrieved": [
            make_chunk(1, "text", article="one"),
            make_chunk(2, "text", article="one"),
            make_chunk(3, "text", article="two"),
            make_chunk(4, "text", article="never-cited"),
        ],
        "checked_sections": [
            CheckedSection(
                index=0,
                title="Alpha",
                bullets=[
                    bullet("First claim.", 1),
                    bullet("Second claim.", 2, 3, verdict=Verdict.PARTIAL),
                ],
                speaker_notes="Context.",
            ),
            CheckedSection(index=1, title="Beta", bullets=[bullet("Third claim.", 3)]),
            CheckedSection(index=2, title="Gamma", bullets=[], failed=True),
        ],
        "needs_review": [
            FlaggedClaim(section_title="Beta", text="Bad claim.", chunk_ids=[99], reason="Fake.")
        ],
    }
    return {**state, **overrides}


def slide_text(slide):
    return "\n".join(s.text_frame.text for s in slide.shapes if s.has_text_frame)


@pytest.fixture
def slides(tmp_path):
    path = tmp_path / "deck.pptx"
    build_pptx(build_layout(make_state(), generated_on=date(2025, 7, 1)), path)
    return list(Presentation(str(path)).slides)


def test_slide_order_and_titles(slides):
    titles = [s.shapes.title.text_frame.text for s in slides]
    expected = ["A deck about testing", "Agenda", "Evidence at a glance", "Alpha", "Beta", "Gamma"]
    assert titles == [*expected, "Needs Review", "Sources"]


def test_every_claim_carries_its_citation(slides):
    body = slides[3].placeholders[1].text_frame
    assert [p.text for p in body.paragraphs] == ["First claim. [1]", "Second claim. [1] [2]"]
    assert body.paragraphs[0].runs[-1].hyperlink.address == "https://news.test/one"


def test_partial_support_is_marked_in_the_notes(slides):
    notes = slides[3].notes_slide.notes_text_frame.text
    assert "PARTIALLY SUPPORTED [1] [2] Second claim." in notes


def test_failed_section_and_flagged_claim(slides):
    assert FAILED_TEXT in slide_text(slides[5])
    assert "Bad claim." in slide_text(slides[6])
    assert all("Bad claim." not in slide_text(s) for s in slides[:6])


def test_sources_list_exactly_the_cited_articles(slides):
    text = slide_text(slides[-1])
    assert "[1] Title of one, Test Wire, 10 Jun 2025" in text
    assert "https://news.test/two" in text
    assert "never-cited" not in text


def test_no_review_slide_when_nothing_is_flagged():
    kinds = [s.kind for s in build_layout(make_state(needs_review=[])).slides]
    assert "review" not in kinds


def test_long_sections_spill_onto_a_second_slide():
    bullets = [bullet("word " * 35, 1) for _ in range(5)]
    section = CheckedSection(index=0, title="Long", bullets=bullets)
    layout = build_layout(make_state(checked_sections=[section], needs_review=[]))
    pages = [s for s in layout.slides if s.kind == "section"]
    assert [p.title for p in pages] == ["Long", "Long (continued)"]
    assert sum(len(p.bullets) for p in pages) == 5


@pytest.mark.parametrize(
    ("text", "figure"),
    [
        ("Prices rose by 3.6% in a year.", "3.6%"),
        ("A $1.5 billion deal was signed.", "$1.5 billion"),
        ("It raised £3bn.", "£3bn"),
        ("The bill came to $500.", "$500"),
        ("The vote is on 17 December 2026.", None),
    ],
)
def test_key_figure(text, figure):
    assert key_figure(text) == figure


def test_overview_counts_and_chart(slides):
    text = slide_text(slides[2])
    assert "claims checked against their sources" in text
    chart = next(s.chart for s in slides[2].shapes if s.has_chart)
    assert list(chart.plots[0].categories) == ["Test Wire"]
    assert list(chart.plots[0].series[0].values) == [3]


def test_report_matches_the_deck():
    report = render_report(build_layout(make_state()))
    assert "- Second claim. [[1]](#source-1) [[2]](#source-2) _(partially supported)_" in report
    assert "## Needs Review" in report
    assert '2. <a id="source-2"></a>Title of two, Test Wire' in report
