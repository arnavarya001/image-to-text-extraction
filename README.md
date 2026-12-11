# Image-to-Text RAG Project

A beginner-friendly Python project that reads scanned PDF pages using OCR and lets you search the extracted text.

## Folder structure

- `data/`: put your scanned PDF here.
- `load.py`: reads PDF pages and uses Tesseract OCR.
- `split.py`: cleans text and creates semantic chunks.
- `embed.py`: creates SBERT embeddings and stores them in ChromaDB.
- `retrieve.py`: performs dense or hybrid retrieval and returns a passage with its page.
- `evaluate.py`: compares Naive RAG and Hybrid RAG.
- `chat.py`: runs the complete project.
- `golden_test_set.csv`: sample evaluation questions.

## Setup

1. Install Python 3.11 or 3.12.
2. Install Tesseract OCR separately. On macOS:

   `brew install tesseract`

3. Create and activate a virtual environment:

   `python3 -m venv .venv`

   `source .venv/bin/activate`

4. Install Python libraries:

   `pip install -r requirements.txt`

5. Put your PDF at `data/The_Bhagavad_Gita.pdf`.
6. Run:

   `python chat.py`

## Important

The answer is the best retrieved passage; this project does not use an LLM. Replace the sample questions and reference answers in `golden_test_set.csv` with questions based on your actual document. The evaluation metrics in this beginner version are simple automatic indicators and should not be presented as human-verified correctness or faithfulness scores.
