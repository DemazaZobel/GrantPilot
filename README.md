# GrantPilot
### An AI-Powered Grant Compliance and Proposal Intelligence System

**Project type:** AI Engineering / Retrieval-Augmented Generation (RAG)  
**Primary domain:** NGO Grant Management and Donor Compliance

---

## Overview

GrantPilot is an AI-powered knowledge assistant designed to help nonprofit organizations navigate donor regulations, grant requirements, and internal organizational documentation.

Grant-seeking organizations often work with extensive documentation from multiple donors, including eligibility requirements, procurement regulations, financial management rules, reporting obligations, and organizational policies. Finding the right information across these documents can be time-consuming and difficult.

GrantPilot aims to address this challenge through Retrieval-Augmented Generation (RAG), combining document retrieval with large language models to provide answers grounded in relevant source documents.

The project uses **Rift Valley**, a fictional Ethiopian nonprofit organization, as its demonstration environment. Its knowledge base brings together donor regulations, synthetic internal organizational documents, and real-world external project references.

The long-term goal is to develop a context-aware grant intelligence system that can support compliance research, grant preparation, and organizational decision-making.

![App](assets/app.png)


## Project Objectives

- **Centralize organizational knowledge:** Make donor regulations and internal documentation accessible through a unified knowledge base.
- **Improve information retrieval:** Retrieve relevant passages from lengthy regulatory and organizational documents.
- **Support compliance research:** Help users investigate donor requirements using relevant source material.
- **Enable conversational interaction:** Allow users to ask follow-up questions without repeatedly providing the entire context.
- **Improve answer reliability:** Evaluate retrieval and generation quality and experiment with techniques that improve performance.
- **Support role-based access:** Eventually ensure users can only retrieve information they are authorized to access.

## Demonstration Organization: Rift Valley

Rift Valley is a fictional, small Ethiopian NGO established in 2016, with its headquarters in Addis Ababa and operations across Ethiopia.

Its program areas include:

- Health
- Water, Sanitation and Hygiene (WASH)
- Climate Resilience

The demonstration knowledge base is designed around three international funding sources:

- United States Agency for International Development (USAID)
- World Bank
- European Union (EU)

Rift Valley's organizational identity, internal structure, and operational records were created synthetically for this project. AI-assisted generation was used to establish a coherent organizational profile and develop supporting internal documentation.

This approach provides a realistic demonstration environment without misrepresenting fictional organizational records as authentic records from an existing NGO.

## Knowledge Base Development and Data Provenance

A central part of GrantPilot's development has been building a diverse knowledge base that reflects the different types of information an NGO may need when managing donor-funded projects.

The knowledge base combines three categories of information.

### 1. Synthetic Organizational Data

A fictional organizational identity was developed for Rift Valley, including its:

- Organizational profile, mission, vision, and program areas.
- Governance structure and departmental responsibilities.
- Internal policies and operational procedures.
- Finance, procurement, HR, and project management records.
- Internal correspondence, reports, and administrative documentation.

ChatGPT was used to help establish the organizational identity and maintain consistency across the fictional organization. Claude was also used to generate supporting synthetic internal documents.

These documents simulate the types of records that may exist within a small NGO, creating a realistic environment for testing document retrieval and, in later phases, access-control mechanisms.

**Data classification:** Synthetic demonstration data. These are not authentic records of a real organization.

### 2. Donor Rulebooks and Regulatory Documents

Official donor regulations and guidance documents were collected to establish the compliance knowledge base.

The collection includes:

| Funding source | Documentation |
|---|---|
| USAID | Historical USAID regulations, ADS guidance, and standard provisions for non-U.S. NGOs |
| U.S. Department of State | Current U.S. Department of State federal award terms and conditions, alongside relevant federal assistance regulations |
| European Union | PRAG 2025 and guidance on the operationalization of MERS for EU-funded humanitarian operations |
| World Bank | World Bank Procurement Regulations and related project procurement guidance |

Both historical and current documentation are retained where relevant. This distinction is particularly important for USAID materials, as historical USAID requirements should not automatically be treated as current U.S. Department of State requirements.

#### PDF-to-Markdown conversion

The collected rulebooks were primarily available as PDF documents. They were processed using **Docling**, a document conversion framework.

The conversion pipeline was configured to support:

- PDF text extraction.
- OCR for scanned document content.
- Document structure preservation.
- Table structure recognition.
- Markdown export.

The resulting Markdown files provide a more structured and consistent representation of the original documents for downstream processing, chunking, embedding, and retrieval.

Docling was selected because preserving document structure and tables is particularly important when processing lengthy donor regulations and compliance guidance.

### 3. External Project Reports and Historical References

Real project reports and evaluations were collected from **ReliefWeb**, a humanitarian information platform managed by the United Nations Office for the Coordination of Humanitarian Affairs (OCHA).

These documents provide examples of actual development and humanitarian projects implemented in Ethiopia, particularly those associated with the project's selected funding sources.

The collection focuses on USAID-, World Bank-, and EU-funded projects.

They serve as external project references for understanding:

- Project implementation approaches.
- Sector-specific activities.
- Geographic contexts.
- Project outcomes and challenges.
- Monitoring and evaluation practices.

**Important provenance distinction:** These projects were implemented by their respective original organizations or institutions. They are not Rift Valley projects, and their implementation experience is never attributed to the fictional organization.

Original project titles, implementing organizations, funding sources, and available publication details are retained to preserve source provenance.

## Current Implementation — Phase 1: Baseline RAG

The first phase establishes a functional RAG pipeline capable of answering direct questions using retrieved documentation.

### Pipeline

1. **Document ingestion:** Load the prepared knowledge-base documents.
2. **Document processing:** Convert source documents into structured text.
3. **Chunking:** Split documents into smaller passages for more targeted retrieval.
4. **Embedding generation:** Generate vector representations using Jina embeddings.
5. **Vector storage:** Store document chunks, vectors, and associated metadata in ChromaDB.
6. **Retrieval:** Identify relevant document passages based on a user's question.
7. **Answer generation:** Provide an answer using the retrieved context.

### Embedding Model Selection

The embedding model was selected after considering alternative models, including `all-MiniLM-L6-v2`.

The final choice for the current baseline is **`jina-embeddings-v5-text-small`**, accessed through the Jina API.

The selection was informed by several considerations:

- **Embedding representation:** The model produces 1,024-dimensional vectors, providing a richer-dimensional representation than the 384-dimensional `all-MiniLM-L6-v2` model.
- **Multilingual capabilities:** Its broad language support provides flexibility for a knowledge base that may include multilingual documentation.
- **Long-context support:** Its maximum input length of 32K tokens provides flexibility for longer text inputs.
- **Retrieval-specific capabilities:** It supports task-specific retrieval modes, including separate query and passage embeddings.
- **Practical experimentation:** The Jina model's embedding visualization appeared more structured in the initial comparison, making it a promising candidate for further retrieval experiments.

The visual comparison was an exploratory observation, not a substitute for retrieval benchmarks. Formal evaluation will determine whether the model actually improves retrieval performance on GrantPilot's dataset.

Model documentation: [Jina Embeddings v5 Text Small](https://jina.ai/models/jina-embeddings-v5-text-small/).

## Model Comparison: t-SNE Visualizations

### Jina Embeddings
![Jina t-SNE Visualization](assets/jenplot.png)

### MiniLM Embeddings
![MiniLM t-SNE Visualization](assets/minilm.png)


This two embedding models were explored: `all-MiniLM-L6-v2` (384 dimensions) and `jina-embeddings-v5-text-small` (1,024 dimensions). Based on their technical capabilities, Jina was selected for GrantPilot's initial RAG pipeline because it offers higher-dimensional embeddings, a longer context window (32K tokens), multilingual support, and task-specific retrieval modes for queries and documents.

These capabilities make Jina a promising fit for GrantPilot's extensive donor regulations and organizational documents. However, higher dimensionality and t-SNE visualizations do not guarantee better retrieval performance. A quantitative evaluation will later compare both models on retrieval quality, answer faithfulness, latency, and cost.

**Licensing note:** The model is published under CC BY-NC 4.0. Its use in this non-commercial experimental project should be distinguished from commercial deployment, which requires separate licensing consideration.

### Why ChromaDB?

**ChromaDB** was selected as the vector database for the initial implementation.

The main considerations were:

- **Vector similarity search:** Enables retrieval of semantically relevant document chunks.
- **Persistent storage:** Allows embeddings and document records to remain available between notebook sessions.
- **Metadata storage:** Supports retaining document information such as source, donor, document type, and access level.
- **Python integration:** Works with the existing Python and LangChain-based RAG workflow.
- **Experimentation:** Provides a practical foundation for testing retrieval strategies before introducing more complex infrastructure.

ChromaDB provides the vector storage and retrieval foundation for the current RAG pipeline.

### Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Development environment | Jupyter Notebook |
| Document conversion | Docling |
| Embedding model | Jina Embeddings v5 Text Small |
| Embedding API | Jina AI |
| Vector database | ChromaDB |
| RAG framework | LangChain |
| Knowledge base | Synthetic organizational data, donor rulebooks, and external project reports |

### Current Capabilities

- Document embedding and vector storage.
- Semantic similarity-based retrieval.
- Retrieval of relevant passages for direct questions.
- Context-grounded question answering.

### Current Limitations

The current implementation is a baseline and does not yet include:

- Conversation history or conversational question resolution.
- Retrieval and generation evaluation.
- Hybrid search or reranking.
- Query rewriting.
- Role-based access control.

These are planned areas of development rather than completed features.

## Development Roadmap

GrantPilot is being developed incrementally. Each phase builds upon the previous implementation, with evaluation used to measure the impact of subsequent improvements.

| Phase | Focus | Status |
|---|---|---|
| 01 | Baseline RAG pipeline | Implemented |
| 02 | Conversational RAG and conversation history | Implemented |
| 03 | Baseline retrieval and answer evaluation | Implemented |
| 04 | RAG optimization experiments | Planned |
| 05 | Comparative evaluation of baseline and optimized systems | Planned |
| 06 | Role-based access control and secure retrieval | Planned |
| 07 | Grant compliance assistance and proposal intelligence | Future development |

## Evaluation Strategy

GrantPilot includes an evaluation pipeline to assess the quality of document retrieval and AI-generated answers. The objective is to establish a measurable baseline that can be used to evaluate and compare future RAG improvements.

### Evaluation Methodology

The evaluation pipeline assesses two main components:

**1. Retrieval Evaluation**

Retrieval quality is measured using:

- **Mean Reciprocal Rank (MRR):** Measures how highly the first relevant document appears in the retrieved results.
- **Normalized Discounted Cumulative Gain (nDCG):** Evaluates the ranking of relevant documents, giving higher importance to relevant results appearing near the top.
- **Keyword Coverage:** Measures how many expected keywords are found in the retrieved documents.

The current implementation uses keyword-based relevance matching.

**2. Answer Evaluation**

Generated answers are evaluated across three dimensions:

- **Accuracy:** Whether the answer is factually correct compared with the reference answer and retrieved context.
- **Completeness:** Whether the answer adequately covers the important information required by the question.
- **Relevance:** Whether the answer directly addresses the user's question.

### Evaluation Architecture

GrantPilot uses separate models for answer generation and answer evaluation:

- **Answer Generation — Gemini:** Google's Gemini model generates responses using the context retrieved from the knowledge base.
- **Answer Evaluation — Llama 3.2:** A locally running Llama 3.2 model, served through Ollama, acts as the evaluation judge. It assesses generated answers without requiring an external API call for each evaluation.

This separation allows the system to use a hosted model for response generation while performing answer evaluation locally.

# Why Local Evaluation with Ollama?

During the initial evaluation experiments, an external LLM API was used as the evaluation judge. However, repeated evaluation requests encountered API rate limits, particularly token-per-minute (TPM) restrictions caused by the large context passed to the judge.

This created a bottleneck when running evaluations across the test dataset.

To address this, the evaluation judge was moved to a locally hosted model using Ollama and Llama 3.2.


### Evaluation Dashboard

An interactive Gradio dashboard provides an interface for running evaluations and inspecting evaluation results.
![Retrieval Evaluation](assets/retrieval.png)
![Answer Evaluation](assets/answer.png)


### Future Improvements

The baseline evaluation will support future experiments involving hybrid search, reranking, query rewriting, and alternative chunking strategies. These optimizations will be evaluated against the baseline using a consistent test dataset to determine their impact on retrieval quality, answer quality, latency, and cost.
## Getting Started

### Prerequisites

- Python 3.12+
- Jina AI API key
- Git
- `uv` package manager

### Installation

Clone the repository:

```bash
git clone <https://github.com/DemazaZobel/GrantPilot>
cd GrantPilot
```

Install dependencies:

```bash
uv sync
```

### Environment Configuration

Create a `.env` file in the project root:

```env
JINA_API_KEY=your_jina_api_key
```

Never commit API keys or other secrets to version control.

### Running the Project

Open the baseline RAG notebook in Jupyter or your preferred notebook environment and execute the cells in order.

Additional setup instructions will be added as the pipeline becomes a reproducible application.

## Project Development Philosophy

GrantPilot is being developed through incremental experimentation rather than treating RAG as a one-time implementation.

The initial pipeline serves as a measurable baseline. Subsequent improvements will be introduced, tested, and compared against that baseline.

This approach makes it possible to understand not only whether an optimization works, but also why it works and whether the improvement justifies its additional complexity.

## Disclaimer

GrantPilot is an experimental AI engineering project using a fictional organization and demonstration knowledge base. It is not an official donor compliance platform and does not replace donor guidance, legal advice, or professional grant management judgment.

External project reports retain their original provenance and are used strictly as reference material. Synthetic organizational documents are created for demonstration and testing purposes.

---

**Built as an exploration of practical RAG engineering, document intelligence, and AI-assisted grant compliance.**