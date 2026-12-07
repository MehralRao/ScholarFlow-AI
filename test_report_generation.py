
import re

import pymupdf

from docx import Document

from config import DATA_DIR, REPORTS_DIR

from core.report_generator import (
    prepare_report,
    export_word,
    export_pdf
)


def main():

    print("=" * 60)
    print("SCHOLARFLOW AI - REPORT GENERATION")
    print("=" * 60)

    session_path = (
        DATA_DIR / "active_automated_session.txt"
    )

    if not session_path.exists():

        print("No active research session.")
        return

    session_id = session_path.read_text(
        encoding="utf-8"
    ).strip()

    if not re.fullmatch(
        r"[a-f0-9]{32}",
        session_id
    ):

        print("Invalid session ID.")
        return

    result_path = (
        DATA_DIR
        / "automated_runs"
        / f"{session_id}.json"
    )

    review_path = (
        DATA_DIR
        / "human_reviews"
        / f"{session_id}.json"
    )

    if not result_path.exists():

        print("Research results are missing.")
        return

    if not review_path.exists():

        print("Human review is required.")
        return

    try:

        print("\nChecking research approval...")

        report = prepare_report(
            result_path,
            review_path
        )

        print("Review integrity check passed!")

        print(
            "Approved findings:",
            report["approved_count"]
        )

        print(
            "Excluded findings:",
            report["rejected_count"]
        )

        output_folder = (
            REPORTS_DIR / session_id
        )

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        word_path = (
            output_folder
            / "ScholarFlow_Research_Report.docx"
        )

        pdf_path = (
            output_folder
            / "ScholarFlow_Research_Report.pdf"
        )

        print("\nGenerating Word report...")

        export_word(report, word_path)

        print("Word report generated.")

        print("\nGenerating PDF report...")

        export_pdf(report, pdf_path)

        print("PDF report generated.")

        print("\nChecking exported documents...")

        word_document = Document(word_path)

        word_paragraphs = len(
            word_document.paragraphs
        )

        with pymupdf.open(pdf_path) as pdf:

            pdf_pages = len(pdf)

            pdf_text = " ".join(
                page.get_text()
                for page in pdf
            )

        if not pdf_text.strip():

            raise ValueError(
                "Generated PDF has no extractable text."
            )

        print("\n" + "=" * 60)
        print("REPORT GENERATION SUMMARY")
        print("=" * 60)

        print("Status: SUCCESS")

        print(
            "Approved findings included:",
            report["approved_count"]
        )

        print(
            "Rejected findings excluded:",
            report["rejected_count"]
        )

        print(
            "Report sections:",
            len(report["sections"])
        )

        print("PDF pages:", pdf_pages)

        print(
            "Word paragraphs:",
            word_paragraphs
        )

        print("\nPDF report:")
        print(pdf_path)

        print("\nWord report:")
        print(word_path)

    except Exception as error:

        print(
            "\nReport generation failed:",
            type(error).__name__
        )

        print("Reason:", str(error))


if __name__ == "__main__":
    main()
