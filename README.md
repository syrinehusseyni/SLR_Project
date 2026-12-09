# SLRResearchAI
### An AI-Powered System for Systematic Literature Review Automation

SLRResearchAI is a Python-based platform designed to automate and support the systematic literature review (SLR) process. It combines Large Language Models (LLMs), academic paper retrieval, hybrid information retrieval, and human-in-the-loop validation to make literature reviews more structured, traceable, and reproducible.

## Key Features

- **Research Question Generation:** Generate research questions and establish a structured review protocol.
- **Academic Literature Search:** Retrieve scientific publications from OpenAlex, Crossref, Semantic Scholar, and arXiv.
- **Intelligent Screening:** Combine rule-based filtering and LLM-assisted title and abstract screening.
- **PDF Acquisition:** Retrieve available full-text papers and manage missing documents.
- **Document Processing:** Extract text from PDFs and divide documents into manageable chunks.
- **AI-Powered Study Cards:** Generate structured information from scientific papers using LLMs.
- **Hybrid Retrieval:** Combine lexical search and semantic embeddings to identify relevant evidence.
- **Citation Verification:** Validate extracted claims and their supporting citations.
- **Quality Assessment:** Evaluate the quality of selected studies.
- **Automated Synthesis:** Generate thematic literature synthesis with verified citations.
- **Human-in-the-Loop Validation:** Integrate review checkpoints to ensure human oversight throughout the workflow.

## Architecture

The system follows a modular, multi-stage pipeline:

1. Research questions and protocol definition
2. Scientific literature retrieval
3. Title and abstract screening
4. Full-text acquisition
5. PDF extraction and study card generation
6. Evidence verification and facet analysis
7. Evidence matrix construction
8. Study quality assessment
9. Narrative synthesis
10. Pipeline orchestration

Human validation gates are integrated into the workflow to support transparent and controlled decisions.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| AI & LLMs | Ollama, Groq, LangChain |
| Embeddings | Nomic Embed Text |
| Information Retrieval | Lexical, Semantic & Hybrid Retrieval |
| Academic Sources | OpenAlex, Crossref, Semantic Scholar, arXiv |
| PDF Processing | PyMuPDF, pypdf |
| Data Validation | Pydantic |
| Configuration | YAML, Python-dotenv |
| Testing | Pytest |

## Project Structure

```text
SLR_Project/
├── app/
├── configs/
├── slrresearch/
│   ├── core/
│   ├── protocol/
│   ├── search/
│   ├── screening/
│   ├── download/
│   ├── extraction/
│   ├── evidence/
│   ├── quality/
│   ├── synthesis/
│   ├── hitl/
│   └── orchestrator/
├── tests/
├── runs/
├── cli.py
├── requirements.txt
├── pytest.ini
└── .env.example
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/syrinehusseyni/SLR_Project.git
cd SLR_Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file based on the provided example:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Configure the required API keys and model settings in `.env`, depending on the selected providers.

For local LLM execution, install and configure Ollama. For cloud-based inference, configure the appropriate Groq API credentials.

## Usage

The project provides a command-line interface to execute individual stages or orchestrate the complete review workflow.

### Generate research questions

```bash
python cli.py questions --run-id demo --topic "Your research topic"
```

### Generate the review protocol

```bash
python cli.py protocol --run-id demo --year-from 2018
```

### Search academic publications

```bash
python cli.py search --run-id demo
```

### Screen retrieved publications

```bash
python cli.py screening --run-id demo
```

### Download full-text papers

```bash
python cli.py download --run-id demo
```

### Extract PDF content

```bash
python cli.py extraction --run-id demo
```

### Generate AI-powered study cards

```bash
python cli.py studycards --run-id demo
```

### Run the complete pipeline

```bash
python cli.py run --run-id demo --dry-run
```

Execute the pipeline:

```bash
python cli.py run --run-id demo
```

The pipeline automatically resumes from completed stages and pauses when human decisions are required.

## Testing

Run the automated test suite:

```bash
pytest
```

Tests marked as `live` are excluded by default because they require actual network or LLM calls.

## Design Principles

- **Modularity:** Each review stage is implemented as an independent component.
- **Reproducibility:** Review artifacts and execution states are organized by run.
- **Traceability:** Evidence and citations are checked throughout the workflow.
- **Human Oversight:** Critical decisions require explicit human validation.
- **Cost Awareness:** LLM calls, token usage, and execution budgets can be controlled.

## Author

**Syrine Housseini**

Computer Engineering Student | AI, LLMs & Intelligent Systems

[GitHub](https://github.com/syrinehusseyni)

---

*SLRResearchAI — Bringing AI-assisted automation and evidence traceability to systematic literature reviews.*