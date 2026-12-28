\# CurriculumTrace

\### A Local-First Academic Document Intelligence Assistant



CurriculumTrace is a document question-answering system designed to retrieve reliable information from lengthy academic documents.



It allows users to ask questions about an academic curriculum and receive answers grounded in the source document, along with supporting PDF page references.



Unlike a general-purpose chatbot, CurriculumTrace is designed around evidence-based responses. It retrieves relevant document passages, provides source references, and abstains when the requested information cannot be established from the document.



\## Key Features



\- \*\*Local LLM inference:\*\* Uses a small open-source language model running locally through Ollama.

\- \*\*Document-aware retrieval:\*\* Extracts and chunks PDF content while preserving page-level metadata.

\- \*\*Hybrid retrieval:\*\* Combines semantic similarity and lexical matching to retrieve relevant passages.

\- \*\*Evidence-based answers:\*\* Displays supporting PDF page references.

\- \*\*Abstention:\*\* Avoids answering when the document does not provide sufficient evidence.

\- \*\*Evaluation framework:\*\* Tests answer quality using 25 questions, including unanswerable questions.

\- \*\*Privacy-conscious architecture:\*\* Document processing, embeddings, and answer generation run locally without paid cloud LLM APIs.



\## Technology Stack



| Component | Technology |

|---|---|

| Programming language | Python |

| Local model runtime | Ollama |

| Language model | qwen2.5:1.5b-instruct |

| Embedding model | nomic-embed-text |

| PDF extraction | PyMuPDF |

| Numerical processing | NumPy |

| Memory monitoring | psutil |



\## Architecture



1\. \*\*PDF ingestion:\*\* Extracts text from the source academic curriculum.

2\. \*\*Chunking:\*\* Divides extracted text into smaller passages while retaining PDF page numbers.

3\. \*\*Embedding generation:\*\* Generates local embeddings for each passage using the embedding model.

4\. \*\*Retrieval:\*\* Combines semantic similarity and lexical relevance to identify useful passages.

5\. \*\*Answer generation:\*\* Sends retrieved evidence to the local language model.

6\. \*\*Evidence and abstention:\*\* Returns an answer with source references or abstains when sufficient evidence is unavailable.

7\. \*\*Evaluation:\*\* Runs a predefined test set and records accuracy, response time, memory usage, and unanswerable-question performance.



\## Source Document



The project uses the AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering, Artificial Intelligence and Machine Learning (AIML), 2021.



The source PDF is included in the `data/` directory if permitted by its distribution terms.



\## Prerequisites



\- Windows, Linux, or macOS.

\- Python 3.10 or later.

\- Git.

\- Ollama installed and running.

\- Sufficient RAM to run the selected local models.



The project was developed and tested on a Windows laptop with 8 GB RAM. Performance may vary depending on the hardware and background processes.



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/niharshinimuvva-hash/CurriculumTrace.git

cd CurriculumTrace

```



\### 2. Create a virtual environment



Windows PowerShell:



```powershell

python -m venv .venv

.venv\\Scripts\\Activate.ps1

```



If PowerShell blocks activation, use:



```powershell

.venv\\Scripts\\activate.bat

```



\### 3. Install dependencies



```powershell

python -m pip install --upgrade pip

pip install -r requirements.txt

```



\### 4. Install and start Ollama



Install Ollama from:



https://ollama.com/



Pull the required models:



```bash

ollama pull qwen2.5:1.5b-instruct

ollama pull nomic-embed-text

```



Ensure Ollama is running before executing the Python scripts.



\### 5. Generate document chunks



```bash

python src/ingest.py

```



This extracts the source PDF text and creates page-aware chunks.



\### 6. Build the embedding index



```bash

python src/build\_index.py

```



This generates local embeddings and saves the index.



\### 7. Search the document



```bash

python src/search.py

```



\### 8. Ask questions



```bash

python src/answer.py

```



\### 9. Run the evaluation



```bash

python src/evaluate.py

```



The evaluation script runs the 25-question test set and records the results in the `results/` directory.



\## Evaluation



The project was evaluated using 25 questions:



\- 10 easy questions.

\- 10 hard questions.

\- 5 unanswerable questions.



Final selected configuration: `TOP\_K = 5`.



| Metric | Result |

|---|---:|

| Test questions | 25 |

| Correct according to automated checker | 25 |

| Test-set accuracy | 100% |

| Average response time | 4.78 seconds |

| Hallucinations on 5 unanswerable questions | 0 |

| Hallucination rate on unanswerable questions | 0% |

| Maximum sampled Python-process RSS | 40.69 MB |



\*\*Measurement notes:\*\*

\- Accuracy represents the result of the automated checker on this particular test set, not universal answer accuracy.

\- Hallucination rate was measured on five unanswerable questions.

\- Memory represents sampled Python-process RSS, not total system or Ollama memory.

\- Citation-page matching does not independently verify the semantic support of every citation.



\## Experiment: Retrieval Configuration



The number of retrieved passages was changed from `TOP\_K = 3` to `TOP\_K = 5`.



| Metric | TOP\_K = 3 | TOP\_K = 5 |

|---|---:|---:|

| Accuracy | 96% | 100% |

| Average response time | 4.37 sec | 4.78 sec |

| Hallucination rate | 20% | 0% |

| Maximum Python-process RSS | 40.77 MB | 40.69 MB |



TOP\_K = 5 was selected because it performed better on the test set, particularly for unanswerable questions. The result is specific to this experiment and does not establish that a larger retrieval value always improves performance.



\## Limitations and Future Improvements



\- Improve validation of whether every generated claim is supported by its cited passages.

\- Improve completeness checks for questions requesting multiple attributes.

\- Detect conflicting numerical information within source documents.

\- Expand evaluation to more documents and a larger question set.

\- Improve retrieval and abstention reliability on unseen questions.



\## Project Structure



```text

CurriculumTrace/

â”‚

â”œâ”€â”€ data/

â”‚   â”œâ”€â”€ aicte\_aiml\_curriculum.pdf

â”‚   â”œâ”€â”€ chunks.jsonl

â”‚   â””â”€â”€ embeddings.npy

â”‚

â”œâ”€â”€ src/

â”‚   â”œâ”€â”€ ingest.py

â”‚   â”œâ”€â”€ build\_index.py

â”‚   â”œâ”€â”€ search.py

â”‚   â”œâ”€â”€ answer.py

â”‚   â””â”€â”€ evaluate.py

â”‚

â”œâ”€â”€ evaluation/

â”‚   â””â”€â”€ evaluation\_questions.json

â”‚

â”œâ”€â”€ results/

â”‚   â”œâ”€â”€ evaluation\_results\_baseline.csv

â”‚   â””â”€â”€ top\_k\_3\_results.csv

â”‚

â”œâ”€â”€ .gitignore

â”œâ”€â”€ requirements.txt

â””â”€â”€ README.md

```



\## Privacy



CurriculumTrace uses local model inference through Ollama. The document embeddings and question-answering process are generated locally. No paid cloud LLM API is required.



\## License and Attribution



The source curriculum document belongs to its respective publisher. Refer to the original AICTE publication and its applicable distribution terms. The project code is provided for educational and demonstration purposes.



