"""Draws the planned slides with python-pptx. No model output decides anything about the file."""

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from app.agents.state import Verdict
from app.output.layout import Deck, Slide, key_figure
from app.textutils import shorten

BRAND = {
    "font": "Arial",
    "ink": RGBColor(0x1B, 0x26, 0x3B),
    "muted": RGBColor(0x5C, 0x67, 0x7D),
    "accent": RGBColor(0x0F, 0x76, 0x6E),
    "warning": RGBColor(0xB4, 0x53, 0x09),
    "dark": RGBColor(0x0B, 0x1F, 0x33),
    "on_dark": RGBColor(0xFF, 0xFF, 0xFF),
    "on_dark_muted": RGBColor(0xB8, 0xC7, 0xD6),
    "panel": RGBColor(0xEE, 0xF5, 0xF4),
    "bright": RGBColor(0x2D, 0xD4, 0xBF),
}
WIDTH, HEIGHT = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.75)
CONTENT_WIDTH = Emu(WIDTH - 2 * MARGIN)
TITLE_LAYOUT, CONTENT_LAYOUT = 0, 1


def _place(shape, left, top, width, height) -> None:
    shape.left, shape.top, shape.width, shape.height = map(Emu, (left, top, width, height))


def _run(paragraph, text: str, size: int, color, *, bold: bool = False, url: str | None = None):
    run = paragraph.add_run()
    run.text = text
    if url:  # before the colour, which should win over the hyperlink style
        run.hyperlink.address = url
    run.font.name = BRAND["font"]
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return run


def _box(page, shape, left, top, width, height, color):
    """A filled shape without outline or shadow."""
    box = page.shapes.add_shape(shape, *map(Emu, (left, top, width, height)))
    box.fill.solid()
    box.fill.fore_color.rgb = color
    box.line.fill.background()
    box.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        box.adjustments[0] = 0.06
    return box


def _label(page, left, top, width, height, text, size, color, *, bold=False, align=PP_ALIGN.LEFT):
    box = page.shapes.add_textbox(*map(Emu, (left, top, width, height)))
    box.text_frame.word_wrap = True
    paragraph = box.text_frame.paragraphs[0]
    paragraph.alignment = align
    _run(paragraph, text, size, color, bold=bold)
    return box


class DeckWriter:
    def __init__(self, deck: Deck) -> None:
        self.deck = deck
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = WIDTH, HEIGHT
        self._fit_layouts_to_widescreen()

    def _fit_layouts_to_widescreen(self) -> None:
        """The stock template is 4:3. Moving its placeholders lets every slide inherit."""
        title, subtitle = list(self.prs.slide_layouts[TITLE_LAYOUT].placeholders)[:2]
        _place(title, MARGIN, Inches(2.0), CONTENT_WIDTH, Inches(1.9))
        _place(subtitle, MARGIN, Inches(4.1), CONTENT_WIDTH, Inches(1.4))
        title, body = list(self.prs.slide_layouts[CONTENT_LAYOUT].placeholders)[:2]
        _place(title, MARGIN, Inches(0.45), CONTENT_WIDTH, Inches(1.05))
        _place(body, MARGIN, Inches(1.75), CONTENT_WIDTH, Inches(4.95))

    def build(self) -> Presentation:
        for number, slide in enumerate(self.deck.slides, start=1):
            if slide.kind == "title":
                self._title_slide(slide)
            else:
                self._content_slide(slide, number)
        properties = self.prs.core_properties
        properties.title = self.deck.title
        properties.author = "NewsDeck AI"
        properties.subject = self.deck.topic
        return self.prs

    def _title_slide(self, slide: Slide) -> None:
        page = self.prs.slides.add_slide(self.prs.slide_layouts[TITLE_LAYOUT])
        page.background.fill.solid()
        page.background.fill.fore_color.rgb = BRAND["dark"]
        _box(
            page,
            MSO_SHAPE.OVAL,
            Inches(9.9),
            Inches(-2.2),
            Inches(5.6),
            Inches(5.6),
            BRAND["accent"],
        )
        _box(
            page,
            MSO_SHAPE.OVAL,
            Inches(11.9),
            Inches(1.9),
            Inches(1.5),
            Inches(1.5),
            BRAND["bright"],
        )
        _box(
            page,
            MSO_SHAPE.RECTANGLE,
            MARGIN,
            Inches(1.3),
            Inches(0.9),
            Inches(0.09),
            BRAND["bright"],
        )
        title, subtitle = page.placeholders[0], page.placeholders[1]
        title.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
        title.text_frame.word_wrap = True
        paragraph = title.text_frame.paragraphs[0]
        paragraph.alignment = PP_ALIGN.LEFT
        _run(paragraph, slide.title, 40, BRAND["on_dark"], bold=True)

        deck = self.deck
        lines = [
            f"Topic: {deck.topic}",
            f"Coverage: {deck.date_from:%d %b %Y} to {deck.date_to:%d %b %Y}",
            f"Generated by NewsDeck AI on {deck.generated_on:%d %b %Y}",
        ]
        for index, line in enumerate(lines):
            frame = subtitle.text_frame
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.alignment = PP_ALIGN.LEFT
            _run(paragraph, line, 18, BRAND["on_dark_muted"])
        _label(
            page,
            MARGIN,
            Inches(6.55),
            CONTENT_WIDTH,
            Inches(0.4),
            "Every claim is linked to its source",
            14,
            BRAND["bright"],
            bold=True,
        )

    def _content_slide(self, slide: Slide, number: int) -> None:
        page = self.prs.slides.add_slide(self.prs.slide_layouts[CONTENT_LAYOUT])
        color = BRAND["warning"] if slide.kind == "review" else BRAND["accent"]
        band = page.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.22), HEIGHT)
        band.fill.solid()
        band.fill.fore_color.rgb = color
        band.line.fill.background()

        title = page.shapes.title.text_frame
        title.word_wrap = True
        title.vertical_anchor = MSO_ANCHOR.BOTTOM
        title.paragraphs[0].alignment = PP_ALIGN.LEFT
        if slide.number:
            _label(
                page,
                MARGIN,
                Inches(0.2),
                Inches(4),
                Inches(0.35),
                f"SECTION {slide.number}",
                12,
                BRAND["accent"],
                bold=True,
            )
        _run(title.paragraphs[0], slide.title, 28, BRAND["ink"], bold=True)

        if slide.kind in ("agenda", "overview"):
            # Drawn with shapes, so remove the body placeholder rather than leave it empty.
            body = page.placeholders[1]._element
            body.getparent().remove(body)
            (self._agenda if slide.kind == "agenda" else self._overview)(page, slide)
        else:
            frame = page.placeholders[1].text_frame
            frame.word_wrap = True
            if slide.kind == "section":
                body = page.placeholders[1]
                _place(body, MARGIN, Inches(1.75), Inches(7.9), Inches(4.95))
                self._section(frame, slide)
                self._evidence_panel(page, slide)
            elif slide.kind == "review":
                self._review(frame, slide)
            else:
                self._sources(frame, slide)
        self._footer(page, number)
        if slide.notes:
            page.notes_slide.notes_text_frame.text = slide.notes

    @staticmethod
    def _paragraphs(frame, count: int):
        """Yield `count` paragraphs, reusing the empty one every text frame starts with."""
        for index in range(count):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.space_after = Pt(10)
            yield paragraph

    @staticmethod
    def _no_bullet(paragraph) -> None:
        properties = paragraph._p.get_or_add_pPr()
        properties.set("marL", "0")
        properties.set("indent", "0")
        # Appended, because the schema wants buNone after any spacing elements.
        properties.append(
            properties.makeelement(
                "{http://schemas.openxmlformats.org/drawingml/2006/main}buNone", {}
            )
        )

    def _agenda(self, page, slide: Slide) -> None:
        """Numbered cards in two columns."""
        width, height, gap = Inches(5.8), Inches(1.05), Inches(0.2)
        for index, bullet in enumerate(slide.bullets):
            left = MARGIN + (index % 2) * (width + Inches(0.23))
            top = Inches(1.85) + (index // 2) * (height + gap)
            _box(page, MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height, BRAND["panel"])
            badge = _box(
                page,
                MSO_SHAPE.OVAL,
                left + Inches(0.2),
                top + Inches(0.225),
                Inches(0.6),
                Inches(0.6),
                BRAND["accent"],
            )
            paragraph = badge.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.CENTER
            _run(paragraph, str(index + 1), 18, BRAND["on_dark"], bold=True)
            text = _label(
                page,
                left + Inches(0.95),
                top,
                width - Inches(1.1),
                height,
                bullet.text,
                16,
                BRAND["ink"],
                bold=True,
            )
            text.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

    def _overview(self, page, slide: Slide) -> None:
        """Headline counts beside a native, editable chart."""
        facts = self.deck.overview
        tiles = [
            (facts.verified, "claims checked against their sources", BRAND["accent"]),
            (facts.articles, "articles cited", BRAND["dark"]),
            (facts.removed, "claims removed for review", BRAND["warning"]),
        ]
        for index, (value, label, color) in enumerate(tiles):
            top = Inches(1.85) + index * Inches(1.6)
            _box(page, MSO_SHAPE.ROUNDED_RECTANGLE, MARGIN, top, Inches(4), Inches(1.4), color)
            number = _label(
                page,
                MARGIN,
                top,
                Inches(1.5),
                Inches(1.4),
                str(value),
                40,
                BRAND["on_dark"],
                bold=True,
                align=PP_ALIGN.CENTER,
            )
            text = _label(
                page,
                MARGIN + Inches(1.5),
                top,
                Inches(2.4),
                Inches(1.4),
                label,
                16,
                BRAND["on_dark"],
            )
            for box in (number, text):
                box.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        if not facts.claims_by_publisher:
            return
        left = Inches(5.25)
        _label(
            page,
            left,
            Inches(1.8),
            Inches(7.3),
            Inches(0.4),
            "Claims backed by each publisher",
            16,
            BRAND["ink"],
            bold=True,
        )
        data = CategoryChartData()
        rows = facts.claims_by_publisher[::-1]  # bar charts draw from the bottom up
        data.categories = [publisher for publisher, _ in rows]
        data.add_series("Claims", [count for _, count in rows])
        chart = page.shapes.add_chart(
            XL_CHART_TYPE.BAR_CLUSTERED, left, Inches(2.25), Inches(7.3), Inches(4.2), data
        ).chart
        chart.has_legend = chart.has_title = False
        chart.font.name, chart.font.size = BRAND["font"], Pt(14)
        chart.font.color.rgb = BRAND["ink"]
        chart.value_axis.visible = chart.value_axis.has_major_gridlines = False
        chart.value_axis.minimum_scale = 0
        chart.category_axis.format.line.fill.background()
        plot = chart.plots[0]
        plot.gap_width = 60
        plot.has_data_labels = True
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        plot.data_labels.font.size = Pt(14)
        plot.series[0].format.fill.solid()
        plot.series[0].format.fill.fore_color.rgb = BRAND["accent"]

    def _evidence_panel(self, page, slide: Slide) -> None:
        """Up to two figures quoted from the claims, then who reported this section."""
        sources = {s.number: s for b in slide.bullets for s in b.sources}
        if not sources:
            return
        left, top, width = Inches(9.0), Inches(1.8), Inches(3.6)
        _box(page, MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, Inches(4.85), BRAND["panel"])
        inner, inner_width = left + Inches(0.15), width - Inches(0.3)
        figures: dict[str, str] = {}
        for index, bullet in enumerate(slide.bullets, start=1):
            figure = key_figure(bullet.text)
            if figure and bullet.verdict is Verdict.SUPPORTED:
                markers = " ".join(f"[{s.number}]" for s in bullet.sources)
                figures.setdefault(figure, f"see point {index} {markers}")
        y = top + Inches(0.15)
        for figure, caption in list(figures.items())[:2]:
            size = 36 if len(figure) <= 8 else 24
            _label(
                page, inner, y, inner_width, Inches(0.7), figure, size, BRAND["accent"], bold=True
            )
            _label(
                page,
                inner,
                y + Inches(0.65),
                inner_width,
                Inches(0.35),
                caption,
                12,
                BRAND["muted"],
            )
            y += Inches(1.15)
        _label(
            page, inner, y, inner_width, Inches(0.35), "REPORTED BY", 12, BRAND["accent"], bold=True
        )
        y += Inches(0.35)
        room = 3 if figures else 5
        for source in list(sources.values())[:room]:
            box = _label(
                page,
                inner,
                y,
                inner_width,
                Inches(0.65),
                f"[{source.number}] {source.publisher}",
                12,
                BRAND["ink"],
                bold=True,
            )
            paragraph = box.text_frame.add_paragraph()
            _run(paragraph, shorten(source.title, 42), 11, BRAND["muted"])
            y += Inches(0.62)

    def _section(self, frame, slide: Slide) -> None:
        for paragraph, bullet in zip(
            self._paragraphs(frame, len(slide.bullets)), slide.bullets, strict=True
        ):
            is_claim = bullet.verdict is not None
            if not is_claim:
                self._no_bullet(paragraph)
            _run(paragraph, bullet.text, 18, BRAND["ink"] if is_claim else BRAND["muted"])
            for source in bullet.sources:
                _run(paragraph, " ", 14, BRAND["accent"])
                _run(
                    paragraph,
                    f"[{source.number}]",
                    14,
                    BRAND["accent"],
                    bold=True,
                    url=source.url,
                )

    def _review(self, frame, slide: Slide) -> None:
        for paragraph, bullet in zip(
            self._paragraphs(frame, len(slide.bullets)), slide.bullets, strict=True
        ):
            _run(paragraph, bullet.text, 18, BRAND["ink"])
            paragraph.add_line_break()
            _run(paragraph, f"Removed: {bullet.reason}", 14, BRAND["warning"])

    def _sources(self, frame, slide: Slide) -> None:
        for paragraph, source in zip(
            self._paragraphs(frame, len(slide.sources)), slide.sources, strict=True
        ):
            self._no_bullet(paragraph)
            paragraph.space_after = Pt(6)
            _run(paragraph, f"[{source.number}] ", 13, BRAND["accent"], bold=True)
            _run(paragraph, source.title, 13, BRAND["ink"], bold=True)
            details = f", {source.publisher}, {source.published:%d %b %Y}"
            _run(paragraph, details, 13, BRAND["muted"])
            paragraph.add_line_break()
            _run(paragraph, source.url, 11, BRAND["muted"], url=source.url)

    def _footer(self, page, number: int) -> None:
        box = page.shapes.add_textbox(MARGIN, Inches(6.9), CONTENT_WIDTH, Inches(0.35))
        paragraph = box.text_frame.paragraphs[0]
        _run(paragraph, f"NewsDeck AI  |  {number}", 11, BRAND["muted"])


def build_pptx(deck: Deck, path: Path) -> None:
    DeckWriter(deck).build().save(str(path))
