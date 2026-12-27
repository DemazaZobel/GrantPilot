import re
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from markdown_it import MarkdownIt

from implementation.answer import answer_question


load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
CSS_FILE = BASE_DIR / "styles" / "styles.css"
CUSTOM_CSS = CSS_FILE.read_text(encoding="utf-8")

# Render Markdown while preventing raw HTML from source documents.
markdown_parser = MarkdownIt("default", {"html": False, "linkify": False, "typographer": True})


FRONT_MATTER_KEYS = (
    "doc_id|title|organization|department|access_role|donor|grant_id|"
    "funding_relationship|version|status|effective_date|synthetic"
)


def fix_tables(text):
    """A chunk can start mid-table; give headerless rows an empty header so they render."""
    lines = text.split("\n")
    fixed = []
    in_table = False

    for i, line in enumerate(lines):
        is_row = line.strip().startswith("|")

        if is_row and not in_table:
            following = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if not re.fullmatch(r"\|[\s:|-]*-[\s:|-]*", following):
                columns = max(line.strip().strip("|").count("|") + 1, 1)
                fixed += ["", "|" + "   |" * columns, "|" + "---|" * columns]

        in_table = is_row
        fixed.append(line)

    return "\n".join(fixed)


def clean_passage(text):
    """Remove file metadata and page markers. Display only; the model still sees everything."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"(?m)^---\s*\n(?=doc_id:)(?:.*\n)*?---\s*$", "", text)
    text = re.sub(rf"(?m)^({FRONT_MATTER_KEYS}):.*$", "", text)
    # "Document control" heading and the table under it
    text = re.sub(r"(?m)^#*[ \t]*Document control.*$\s*(^\|.*$\n?)*", "", text)
    text = re.sub(r"\A(\s*---[ \t]*\n)+", "", text.strip())
    return fix_tables(text.strip())


def format_message(text):
    """Simple box for empty and error states."""
    return f'<div class="sources-empty">{text}</div>'


def format_context(documents):
    """Show the text of each retrieved passage."""

    if not documents:
        return format_message("No relevant documents were found.")

    cleaned = [clean_passage(doc.page_content) for doc in documents]
    passages = "".join(
        f'<div class="source"><div class="source-label">Source {number}</div>'
        f'{markdown_parser.render(text)}</div>'
        for number, text in enumerate(filter(None, cleaned), start=1)
    )

    return f'<div class="sources"><h3>Sources</h3>{passages}</div>'


def to_text(content):
    """Gradio can return message content as a list of blocks; keep only the text."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content)


def add_message(message, history):
    """Show the user's message right away and clear the input."""
    if not message or not message.strip():
        return message, history
    return "", history + [{"role": "user", "content": message}]


def respond(history):
    """Answer the latest user message and show its sources."""
    if not history or history[-1]["role"] != "user":
        return history, gr.skip()

    prior = [{"role": m["role"], "content": to_text(m["content"])} for m in history[:-1]]
    question = to_text(history[-1]["content"])

    try:
        answer, documents = answer_question(question, prior)
        sources = format_context(documents)
    except Exception as error:
        print(f"Error processing question: {error}")
        answer = "Sorry, something went wrong. Please try again."
        sources = format_message("No sources to show.")

    return history + [{"role": "assistant", "content": answer}], sources


def main():
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="GrantPilot") as ui:

        gr.Markdown("# 🏢 GrantPilot Expert Assistant\nAsk me anything about Rift Valley!")

        with gr.Row():
            with gr.Column(scale=1):
                chatbot = gr.Chatbot(label="💬 Conversation", height=600, buttons=["copy", "copy_all"])
                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask anything about Rift Valley...",
                    show_label=False,
                )

            with gr.Column(scale=1):
                context_html = gr.HTML(value=format_message("Sources will appear here."))

        message.submit(
            add_message, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(respond, inputs=chatbot, outputs=[chatbot, context_html])

    ui.launch(inbrowser=True, theme=theme, css=CUSTOM_CSS)


if __name__ == "__main__":
    main()