#!/usr/bin/env python3
"""Zamienia lokalne pliki HTML (z dysku komputera) na PDF.

Instalacja (jednorazowo):
    pip install playwright
    playwright install chromium

Użycie:
    python html_to_pdf.py strona.html
    python html_to_pdf.py strona.html -o wynik.pdf
    python html_to_pdf.py a.html b.html c.html        # kilka plików naraz
    python html_to_pdf.py *.html                      # wszystkie pliki z folderu
    python html_to_pdf.py strona.html --landscape --format Letter

Plik PDF domyślnie zapisuje się obok pliku HTML, pod tą samą nazwą.
Obrazki, CSS i skrypty podlinkowane względnymi ścieżkami są wczytywane normalnie.
"""

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright, Error as PlaywrightError


def convert(files, output, page_format, landscape, margin):
    ok_all = True
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context()
        for f in files:
            src = Path(f).expanduser().resolve()
            if not src.is_file():
                print(f"BŁĄD  nie znaleziono pliku: {f}", file=sys.stderr)
                ok_all = False
                continue

            if output and len(files) == 1:
                out_path = Path(output).expanduser().resolve()
            else:
                out_path = src.with_suffix(".pdf")

            page = context.new_page()
            try:
                page.goto(src.as_uri(), wait_until="load", timeout=60_000)
                page.emulate_media(media="screen")
                page.pdf(
                    path=str(out_path),
                    format=page_format,
                    landscape=landscape,
                    print_background=True,
                    margin={"top": margin, "bottom": margin, "left": margin, "right": margin},
                )
                print(f"OK    {src.name} -> {out_path}")
            except PlaywrightError as e:
                print(f"BŁĄD  {src.name}: {str(e).splitlines()[0]}", file=sys.stderr)
                ok_all = False
            finally:
                page.close()
        browser.close()
    return ok_all


def main():
    parser = argparse.ArgumentParser(description="Konwertuje lokalne pliki HTML na PDF.")
    parser.add_argument("files", nargs="+", help="ścieżka(i) do plików .html")
    parser.add_argument("-o", "--output", help="nazwa pliku PDF (tylko przy jednym pliku)")
    parser.add_argument("--format", default="A4", help="rozmiar papieru, np. A4, Letter (domyślnie A4)")
    parser.add_argument("--landscape", action="store_true", help="orientacja pozioma")
    parser.add_argument("--margin", default="10mm", help="margines, np. 10mm (domyślnie 10mm)")
    args = parser.parse_args()

    if args.output and len(args.files) > 1:
        parser.error("--output można użyć tylko z jednym plikiem")

    ok = convert(args.files, args.output, args.format, args.landscape, args.margin)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()