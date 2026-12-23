
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.datamodel.accelerator_options import (
    AcceleratorDevice,
    AcceleratorOptions,
)


# --------------------------------------------------
# 1. DIRECTORY CONFIGURATION
# --------------------------------------------------

INPUT_DIR = Path("data/company_rift_valley/projects")

OUTPUT_DIR = Path(
    "data_markdown/company_rift_valley/projects"
)


# --------------------------------------------------
# 2. DOCLING CONFIGURATION
# --------------------------------------------------

pipeline_options = PdfPipelineOptions()

pipeline_options.accelerator_options = AcceleratorOptions(
    device=AcceleratorDevice.CPU,
    num_threads=4,
)

pipeline_options.do_ocr = True

pipeline_options.do_table_structure = True

pipeline_options.table_structure_options.mode = (
    TableFormerMode.ACCURATE
)


# --------------------------------------------------
# 3. INITIALIZE DOCUMENT CONVERTER
# --------------------------------------------------

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)


# --------------------------------------------------
# 4. EXPORT MARKDOWN WITH PAGE MARKERS
# --------------------------------------------------

def export_markdown_with_page_markers(doc) -> str:

    markdown_pages = []

    for page_no in sorted(doc.pages.keys()):

        page_markdown = doc.export_to_markdown(
            page_no=page_no
        )

        if page_markdown.strip():

            page_section = (
                f"<!-- PAGE: {page_no} -->\n\n"
                f"{page_markdown.strip()}"
            )

            markdown_pages.append(page_section)

    return "\n\n---\n\n".join(markdown_pages)


# --------------------------------------------------
# 5. CONVERT ALL PROJECT PDFS
# --------------------------------------------------

def convert_all_projects():

    pdf_files = sorted(INPUT_DIR.rglob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {INPUT_DIR}")
        return

    print(f"Found {len(pdf_files)} project PDFs.\n")

    successful = 0
    skipped = 0
    failed = 0

    for pdf_path in pdf_files:

        relative_path = pdf_path.relative_to(INPUT_DIR)

        md_output_path = (
            OUTPUT_DIR / relative_path
        ).with_suffix(".md")

        md_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if md_output_path.exists():
            print(f"[SKIP] {pdf_path}")
            skipped += 1
            continue

        print(f"[PROCESSING] {pdf_path}")

        try:

            result = converter.convert(str(pdf_path))

            markdown = export_markdown_with_page_markers(
                result.document
            )

            if not markdown.strip():
                raise ValueError(
                    "Conversion produced empty Markdown."
                )

            md_output_path.write_text(
                markdown,
                encoding="utf-8",
            )

            print(f"[DONE] Saved: {md_output_path}\n")
            successful += 1

        except Exception as error:

            print(f"[ERROR] {pdf_path}")
            print(f"Reason: {error}\n")

            failed += 1

    # --------------------------------------------------
    # 6. CONVERSION SUMMARY
    # --------------------------------------------------

    print("\n========== PROJECT CONVERSION SUMMARY ==========")
    print(f"Successful: {successful}")
    print(f"Skipped:    {skipped}")
    print(f"Failed:     {failed}")
    print("================================================")


# --------------------------------------------------
# 7. RUN
# --------------------------------------------------

if __name__ == "__main__":
    convert_all_projects()
