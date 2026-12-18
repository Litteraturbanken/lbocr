"""Render a bounded set of PDF pages for a client application."""

from pathlib import Path


def render(pdf: Path, first_page: int | None, output: Path, width: int = 480) -> dict:
    import pymupdf

    if width < 100 or width > 1600:
        raise ValueError("Preview width must be between 100 and 1600 pixels")
    with pymupdf.open(pdf) as doc:
        if doc.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported")
        if doc.page_count == 0:
            raise ValueError("The PDF has no pages")
        first = first_page if first_page is not None else max(1, (doc.page_count + 1) // 2 - 1)
        first = max(1, min(first, doc.page_count))
        output.mkdir(parents=True, exist_ok=True)
        pages = []
        for number in range(first, min(first + 3, doc.page_count + 1)):
            page = doc[number - 1]
            scale = width / page.rect.width
            target = output / f"page-{number}.png"
            page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).save(str(target))
            pages.append({"number": number, "image": str(target.resolve())})
        return {"file": str(pdf.resolve()), "page_count": doc.page_count, "pages": pages}


def render_page(pdf: Path, number: int, output: Path, width: int = 1400) -> Path:
    """Render one page at higher resolution for the temporary enlarged view."""
    import pymupdf

    if width < 100 or width > 1600:
        raise ValueError("Preview width must be between 100 and 1600 pixels")
    with pymupdf.open(pdf) as doc:
        if doc.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported")
        if number < 1 or number > doc.page_count:
            raise ValueError("Page number is outside the PDF")
        page = doc[number - 1]
        output.mkdir(parents=True, exist_ok=True)
        target = output / f"page-{number}-large.png"
        scale = width / page.rect.width
        page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).save(str(target))
        return target.resolve()
