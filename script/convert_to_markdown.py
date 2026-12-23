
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

INPUT_DIR = Path("data/rulebooks")
OUTPUT_DIR = Path("data_markdown/rulebooks")


# --------------------------------------------------
# 2. DOCLING CONFIGURATION
# --------------------------------------------------

pipeline_options = PdfPipelineOptions()

# Run models locally on the CPU
pipeline_options.accelerator_options = AcceleratorOptions(
    device=AcceleratorDevice.CPU,
    num_threads=4,
)

# Enable OCR for scanned documents
pipeline_options.do_ocr = True

# Enable table structure recognition
pipeline_options.do_table_structure = True

# Prioritize table recognition accuracy
pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE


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
    """
    Export each document page separately and preserve
    its original page number in the Markdown output.
    """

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
# 5. CONVERT ALL PDF DOCUMENTS
# --------------------------------------------------

def convert_all_pdfs():

    pdf_files = sorted(INPUT_DIR.rglob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {INPUT_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF documents.\n")

    successful = 0
    skipped = 0
    failed = 0

    for pdf_path in pdf_files:

        # Preserve the original donor folder structure
        relative_path = pdf_path.relative_to(INPUT_DIR)

        md_output_path = (
            OUTPUT_DIR / relative_path
        ).with_suffix(".md")

        # Create the necessary output directories
        md_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Skip documents that have already been converted
        if md_output_path.exists():
            print(f"[SKIP] {pdf_path}")
            skipped += 1
            continue

        print(f"[PROCESSING] {pdf_path}")

        try:
            # Convert PDF
            result = converter.convert(str(pdf_path))

            # Export Markdown with page references
            markdown = export_markdown_with_page_markers(
                result.document
            )

            # Save Markdown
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

    # Final summary
    print("\n========== CONVERSION SUMMARY ==========")
    print(f"Successful: {successful}")
    print(f"Skipped:    {skipped}")
    print(f"Failed:     {failed}")
    print("========================================")


# --------------------------------------------------
# 6. RUN
# --------------------------------------------------

if __name__ == "__main__":
    convert_all_pdfs()
