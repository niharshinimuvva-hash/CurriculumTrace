# CurriculumTrace
### A Local-First Academic Document Intelligence Assistant

CurriculumTrace is a document question-answering system designed to retrieve reliable information from lengthy academic documents.

It allows users to ask questions about an academic curriculum and receive answers grounded in the source document, along with supporting PDF page references.

Unlike a general-purpose chatbot, CurriculumTrace focuses on evidence-based responses. It retrieves relevant document passages, provides source references, and abstains when the requested information cannot be established from the document.

## Key Features

- **Local LLM inference:** Uses a small open-source language model running locally through Ollama.
- **Document-aware retrieval:** Extracts and chunks PDF content while preserving page-level metadata.
- **Hybrid retrieval:** Combines semantic similarity and lexical matching to retrieve relevant passages.
- **Evidence-based answers:** Displays supporting PDF page references.
- **Abstention:** Avoids answering when the document does not provide sufficient evidence.
- **Evaluation framework:** Tests answer quality using 25 questions, including unanswerable questions.
- **Privacy-conscious architecture:** Document processing, embeddings, and answer generation run locally without paid cloud LLM APIs.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Local model runtime | Ollama |
| Language model | qwen2.5:1.5b-instruct |
| Embedding model | nomic-embed-text |
| PDF extraction | PyMuPDF |
| Numerical processing | NumPy |
| Memory monitoring | psutil |

## Architecture

1. **PDF ingestion:** Extracts text from the source academic curriculum.
2. **Chunking:** Divides extracted text into smaller passages while retaining PDF page numbers.
3. **Embedding generation:** Generates local embeddings for each passage using the embedding model.
4. **Retrieval:** Combines semantic similarity and lexical relevance to identify useful passages.
5. **Answer generation:** Sends retrieved evidence to the local language model.
6. **Evidence and abstention:** Returns an answer with source references or abstains when sufficient evidence is unavailable.
7. **Evaluation:** Runs a predefined test set and records accuracy, response time, memory usage, and unanswerable-question performance.

## Source Document

The project uses the **AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering, Artificial Intelligence and Machine Learning (AIML), 2021**.

The repository includes the source curriculum PDF:

`data/aicte_aiml_curriculum.pdf`

It also includes preprocessed document chunks and precomputed embeddings:

- `data/chunks.jsonl`
- `data/embeddings.npy`

These files allow the evaluator to run the question-answering system without repeating PDF ingestion or embedding generation.

The source curriculum belongs to its respective publisher. Refer to the original AICTE publication and applicable distribution terms.

## Prerequisites

- Windows 10/11 (the development and testing environment).
- Python 3.10 or later.
- Git.
- Ollama installed and running.
- Sufficient RAM to run the selected local models.

**Test environment:** Windows laptop with 8 GB RAM. Performance may vary depending on hardware and background processes.

Linux and macOS compatibility have not been independently verified.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/niharshinimuvva-hash/CurriculumTrace.git
cd CurriculumTrace
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use:

```powershell
.venv\Scripts\activate.bat
```

### 3. Install Python dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Ollama and download the models

Install Ollama from:

https://ollama.com/

Pull the required models:

```powershell
ollama pull qwen2.5:1.5b-instruct
ollama pull nomic-embed-text
```

Ensure Ollama is running before executing the Python scripts.

The first-time model downloads require an internet connection. Subsequent inference runs locally.

## Quick Start

The repository already contains the extracted document chunks and precomputed embeddings.

After installing the dependencies, Ollama, and both models, you can directly start asking questions:

```powershell
python src/answer.py
```

To run the complete 25-question evaluation:

```powershell
python src/evaluate.py
```

**You do not need to run `ingest.py` or `build_index.py` for the quick start.**

## Rebuilding the Knowledge Base

If you want to regenerate the chunks and embeddings from the source PDF, run:

### 1. Generate document chunks

```powershell
python src/ingest.py
```

This extracts the source PDF text and creates page-aware chunks.

### 2. Build the embedding index

```powershell
python src/build_index.py
```

This generates local embeddings and saves the index.

### 3. Search the document

```powershell
python src/search.py
```

### 4. Ask questions

```powershell
python src/answer.py
```

### 5. Run evaluation

```powershell
python src/evaluate.py
```

The evaluation script runs the 25-question test set and records the results in the `results/` directory.

## Evaluation

The project was evaluated using 25 questions:

- 10 easy questions.
- 10 hard questions.
- 5 unanswerable questions.

Final selected configuration: `TOP_K = 5`.

### Final baseline results

| Metric | Result |
|---|---:|
| Test questions | 25 |
| Correct according to automated checker | 25 |
| Test-set accuracy | 100% |
| Average response time | 4.78 seconds |
| Hallucinations on 5 unanswerable questions | 0 |
| Hallucination rate on unanswerable questions | 0% |
| Maximum sampled Python-process RSS | 40.69 MB |

### Measurement notes

- Accuracy represents the result of the automated checker on this particular test set, not universal answer accuracy.
- Hallucination rate was measured on five unanswerable questions.
- Memory represents sampled Python-process RSS, not total system or Ollama memory.
- Answer correctness and citation-page matching are evaluated separately. An answer may contain the expected information while its cited page does not match the expected page set. The automated correctness checker primarily evaluates answer content for answerable questions and abstention behavior for unanswerable questions. Citation-page matching does not independently establish semantic citation validity.

### Evaluation files

The repository includes the question set and per-question evaluation results:

- [Evaluation questions: all 25 test questions](evaluation/evaluation_questions.json)
- [Final baseline: TOP_K=5 per-question results](results/evaluation_results_baseline.csv)
- [TOP_K=3 experiment results](results/top_k_3_results.csv)

The baseline CSV contains the recorded questions, expected answers, generated answers, correctness results, and available evaluation metadata.

## Experiment: Retrieval Configuration

The number of retrieved passages was changed from `TOP_K = 3` to `TOP_K = 5`.

| Metric | TOP_K = 3 | TOP_K = 5 |
|---|---:|---:|
| Accuracy | 96% | 100% |
| Average response time | 4.37 sec | 4.78 sec |
| Hallucination rate | 20% | 0% |
| Maximum Python-process RSS | 40.77 MB | 40.69 MB |

`TOP_K = 5` was selected because it performed better on the test set, particularly for unanswerable questions. The result is specific to this experiment and does not establish that a larger retrieval value always improves performance.

## Observed Failure Cases and Improvements

Three notable issues were identified during the TOP_K=3 experiment and supplementary spot-checks. These should not be interpreted as failures in the final TOP_K=5 baseline evaluation.

1. **Unreliable abstention:** A TOP_K=3 run returned an unrelated address for a question about information absent from the curriculum. A proposed improvement is stricter evidence validation and a consistent abstention response.
2. **Incomplete answer:** A supplementary question asking for both the internship course code and credits received an answer containing the credits but omitting the course code. A proposed improvement is answer-completeness validation for multi-attribute questions.
3. **Conflicting source information:** The curriculum contains an inconsistency between a narrative credit total and a category table. A proposed improvement is conflict detection that reports both source statements rather than silently selecting one.

These observations help identify areas for improvement beyond the predefined evaluation set.

## Limitations and Future Improvements

- Improve validation of whether every generated claim is supported by its cited passages.
- Improve completeness checks for questions requesting multiple attributes.
- Detect conflicting numerical information within source documents.
- Expand evaluation to more documents and a larger question set.
- Improve retrieval and abstention reliability on unseen questions.

## Project Structure

```text
CurriculumTrace/
|
|-- data/
|   |-- aicte_aiml_curriculum.pdf
|   |-- chunks.jsonl
|   |-- embeddings.npy
|
|-- src/
|   |-- ingest.py
|   |-- build_index.py
|   |-- search.py
|   |-- answer.py
|   |-- evaluate.py
|
|-- evaluation/
|   |-- evaluation_questions.json
|
|-- results/
|   |-- evaluation_results_baseline.csv
|   |-- top_k_3_results.csv
|   |-- baseline_summary.txt
|
|-- docs/
|   |-- one_page_execution_note.md
|
|-- deliverables/
|   |-- CurriculumTrace_Part_C_University_Scoring.xlsx
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## Privacy

CurriculumTrace uses local model inference through Ollama. Document embeddings and question-answering are generated locally. No paid cloud LLM API is required.

The initial model downloads require internet access. Once the models are installed, inference can run locally.

## License and Attribution

The source curriculum document belongs to its respective publisher. Refer to the original AICTE publication and its applicable distribution terms.

The project code is provided for educational and demonstration purposes.

## Additional Deliverables

- [One-page execution note](docs/one_page_execution_note.md)
- [University scoring workbook](deliverables/CurriculumTrace_Part_C_University_Scoring.xlsx)