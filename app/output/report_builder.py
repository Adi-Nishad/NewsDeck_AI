"""Writes the same content as a Markdown report."""

from pathlib import Path

from app.agents.state import Verdict
from app.output.layout import Bullet, Deck


def _bullet(bullet: Bullet) -> str:
    if bullet.verdict is None:
        return f"_{bullet.text}_"
    markers = " ".join(f"[[{s.number}]](#source-{s.number})" for s in bullet.sources)
    partial = " _(partially supported)_" if bullet.verdict is Verdict.PARTIAL else ""
    return f"- {bullet.text} {markers}{partial}"


def render_report(deck: Deck) -> str:
    lines = [
        f"# {deck.title}",
        "",
        f"**Topic:** {deck.topic}  ",
        f"**Coverage:** {deck.date_from:%d %b %Y} to {deck.date_to:%d %b %Y}  ",
        f"**Generated:** {deck.generated_on:%d %b %Y}",
    ]
    for section in deck.sections:
        lines += ["", f"## {section.title}", "", *map(_bullet, section.bullets)]
        if section.gap and section.gap != section.bullets[0].text:
            lines += ["", f"> **Evidence gap:** {section.gap}"]
    if deck.review:
        lines += [
            "",
            "## Needs Review",
            "",
            "The citation checker could not verify these claims, so they are not in the deck.",
            "",
            *(f"- {b.text}\n  - **Removed:** {b.reason}" for b in deck.review),
        ]
    if deck.sources:
        lines += ["", "## Sources", ""]
        for s in deck.sources:
            lines.append(
                f'{s.number}. <a id="source-{s.number}"></a>{s.title}, {s.publisher}, '
                f"{s.published:%d %b %Y}, <{s.url}>"
            )
    return "\n".join(lines) + "\n"


def build_report(deck: Deck, path: Path) -> None:
    path.write_text(render_report(deck), encoding="utf-8")
