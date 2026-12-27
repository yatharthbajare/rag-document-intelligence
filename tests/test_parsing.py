import io

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from sidenote.parsing import ParseError, parse


def pdf(pages: list[list[str]], bookmarks: dict[str, int] | None = None, password=None) -> bytes:
    """Build a PDF from lines of text. Bookmarks map a heading to its outline level."""
    from reportlab.lib.pdfencrypt import StandardEncryption

    buffer = io.BytesIO()
    encrypt = StandardEncryption(password, canPrint=1) if password else None
    page = canvas.Canvas(buffer, pagesize=A4, encrypt=encrypt)
    for lines in pages:
        text = page.beginText(60, 780)
        for line in lines:
            text.textLine(line)
            if bookmarks and line in bookmarks:
                page.bookmarkPage(line)
                page.addOutlineEntry(line, line, level=bookmarks[line])
        page.drawText(text)
        page.showPage()
    page.save()
    return buffer.getvalue()


def test_markdown_keeps_heading_path_and_drops_front_matter():
    source = (
        b"---\ntitle: x\n---\n# Guide\n\n## Setup\n\nInstall it.\n\n### Windows\n\nUse the exe."
    )
    parsed = parse("guide.md", source)
    assert parsed.title == "Guide"
    assert [(b.section, b.text) for b in parsed.blocks] == [
        (["Setup"], "Install it."),
        (["Setup", "Windows"], "Use the exe."),
    ]


def test_heading_numbers_outrank_wrong_heading_levels():
    parsed = parse(
        "a.md", b"# T\n\n## 6 Six\n\n### 6.2 B\n\nb\n\n#### 6.3 C\n\nc\n\n## Appendix A\n\nd"
    )
    assert [b.section for b in parsed.blocks] == [
        ["6 Six", "6.2 B"],
        ["6 Six", "6.3 C"],
        ["Appendix A"],
    ]


def test_html_ignores_page_chrome_and_never_loses_nested_items():
    source = b"""<title>Rules</title><nav>Menu</nav><script>alert(1)</script>
    <ol><li>One<ul><li>Inner</li></ul></li><ol><li>Misplaced</li></ol></ol>
    <table><tr><th>Level</th><th>Days</th></tr><tr><td>A</td><td>30</td></tr></table>"""
    text = "\n".join(b.text for b in parse("rules.html", source).blocks)
    assert "Menu" not in text and "alert" not in text
    assert text == "- One\n  - Inner\n  - Misplaced\nLevel | Days\nA | 30"


def test_html_keeps_words_apart_across_inline_tags():
    parsed = parse("a.html", b"<p>Pay <b>now</b>, or <i>later</i>.<br>Then stop.</p>")
    assert parsed.blocks[0].text.startswith("Pay now, or later.")


def test_pdf_uses_bookmarks_for_sections_and_records_pages():
    data = pdf(
        [["Terms", "Payment is due in 30 days."], ["Ending", "Either side may end this."]],
        {"Terms": 0, "Ending": 0},
    )
    blocks = parse("contract.pdf", data).blocks
    assert [(b.section, b.page, b.text) for b in blocks] == [
        (["Terms"], 1, "Payment is due in 30 days."),
        (["Ending"], 2, "Either side may end this."),
    ]


def test_pdf_without_bookmarks_falls_back_to_numbered_headings():
    blocks = parse("c.pdf", pdf([["4.2 Payment terms", "Payment is due in 30 days."]])).blocks
    assert blocks[0].section == ["4.2 Payment terms"]


def test_pdf_strips_running_headers_and_page_numbers():
    body = ["Filler that opens the page.", "{}", "Filler that closes the page."]
    pages = [
        ["ACME confidential", *(line.format(f"Fact number {n} is here.") for line in body)]
        + [f"Page {n}"]
        for n in range(1, 7)
    ]
    text = " ".join(b.text for b in parse("c.pdf", pdf(pages)).blocks)
    assert "ACME" not in text and "Page" not in text
    assert all(f"Fact number {n}" in text for n in range(1, 7))


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("notes.docx", b"x", "PDF, markdown"),
        ("noextension", b"x", "PDF, markdown"),
        ("empty.md", b"  \n", "No text found"),
        ("latin.md", "caf\xe9".encode("latin-1"), "UTF-8"),
        ("fake.pdf", b"hello", "isn't a PDF"),
        ("broken.pdf", b"%PDF-1.7 nonsense", "damaged"),
        ("scan.pdf", pdf([[]]), "OCR"),
        ("locked.pdf", pdf([["secret"]], password="pw"), "password protected"),
    ],
)
def test_unreadable_files_explain_themselves(name, data, message):
    with pytest.raises(ParseError, match=message):
        parse(name, data)
