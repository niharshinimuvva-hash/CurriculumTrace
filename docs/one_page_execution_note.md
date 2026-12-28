# CurriculumTrace: Execution Note

## 1. Tools and Technologies Used

The project was developed using the following tools and technologies:

| Tool | Purpose |
|---|---|
| Python 3.13 | Application development and evaluation |
| Ollama | Local LLM inference |
| Qwen2.5 1.5B Instruct | Local question-answer generation |
| Nomic Embed Text | Local document embeddings |
| PyMuPDF | PDF text extraction |
| NumPy | Embedding storage and similarity calculations |
| psutil | Python-process memory monitoring |
| Git and GitHub | Version control and project submission |
| PowerShell | Development and execution environment |

No paid cloud LLM API was used. Document processing, embedding generation and inference were performed locally.

## 2. Time Spent

**Total development time: 10 hours**

The 10 hours were spent on document inspection, PDF ingestion, chunking, embedding generation, retrieval and answer generation, evaluation, retrieval experiments, university research, and project documentation.

## 3. What I Would Build in Week One

If given the opportunity to continue developing CurriculumTrace during the first week, I would focus on making it more reliable and useful for university academic teams.

**Day 1: Improve evidence validation**
- Validate whether generated answers are actually supported by retrieved passages.
- Improve citation relevance and page-level traceability.

**Day 2: Improve answer completeness**
- Detect questions requesting multiple pieces of information.
- Check whether every requested attribute is included in the answer.

**Day 3: Handle conflicting information**
- Identify contradictory values or statements across document sections.
- Present both supporting passages instead of silently selecting one.

**Day 4: Improve document usability**
- Add support for uploading and processing additional academic PDFs.
- Make document selection and source navigation easier.

**Day 5: Build a simple user interface**
- Develop a lightweight interface for academic coordinators.
- Display answers, source passages, PDF page references and abstention explanations.

**Day 6: Expand evaluation**
- Test with multiple academic documents and additional question sets.
- Evaluate retrieval quality, answer completeness and abstention reliability.

**Day 7: Demonstrate the workflow**
- Prepare a demonstration using real curriculum documents.
- Collect feedback from potential academic users and prioritize improvements.

## 4. Expected Outcome

By the end of the first week, I aim to have a more reliable local-first academic document assistant with improved evidence validation, multi-document support and a simple interface suitable for demonstrating its value to university academic teams.

The priority would be reliability and traceability rather than adding features without validating their usefulness.