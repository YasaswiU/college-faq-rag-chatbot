## 🚀 Live Demo

**Try the College FAQ RAG Chatbot here:**

[Open Live Chatbot](https://college-faq-rag-chatbot-xawtp7hhwxfutp6aguirqb.streamlit.app/)

Ask questions about college facilities, library timings, attendance, admissions, and more.

## 💻 GitHub Repository

[View Source Code](https://github.com/YasaswiU/college-faq-rag-chatbot)
# 🎓 College FAQ – RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **strictly from a supplied FAQ dataset**.
If the answer is not in the dataset, it replies exactly:

> I could not find this information in the provided dataset.

> ⚠️ **Demonstration data.** `data/college_faq.csv` contains 36 *fictional* FAQ records written for this
> assignment. They are **not** verified information from any real college.

---

## 1. Project overview

| Step | What happens | Where |
|------|--------------|-------|
| 1 | Load a CSV/JSON dataset, clean it (trim, drop empty rows and duplicates) | `rag_engine.load_dataset` |
| 2 | Convert every record to a searchable document (`Question: … Answer: …`) | `rag_engine.build_documents` |
| 3 | Create sentence embeddings (`all-MiniLM-L6-v2`) | `SentenceTransformerEmbedder` |
| 4 | Store embeddings in a FAISS index (cosine similarity) | `FaissVectorStore` |
| 5 | Retrieve the **top 3** most similar records for each question | `RAGEngine.retrieve` |
| 6 | Send **only** the retrieved context + the question to a Groq Llama model | `build_user_prompt`, `GroqLLM` |
| 7 | Enforce grounded answers with a strict prompt and code-level guards | `SYSTEM_PROMPT`, `RAGEngine.answer` |
| 8 | Show a chat UI with sources, similarity scores and history | `app.py` |

## 2. Architecture

```
                    ┌───────────────────────────────────────────────────────────┐
  data/college_faq.csv ──► clean ──► documents ──► embeddings ──► FAISS index   │  (built once at startup)
                    └───────────────────────────────────────────────────────────┘

 User question ─► validate ─► embed ─► FAISS top-3 ─► best score ≥ threshold? ──no──► "I could not find this
 (Streamlit)                                                   │                       information in the
       ▲                                                       yes                     provided dataset."
       │                                                       ▼                       (LLM is NOT called)
       │                                   prompt = system rules + <context> top-3 records </context>
       │                                            + <question> … </question>
       │                                                       ▼
       │                                         Groq Llama (temperature 0)
       │                                                       ▼
       └──────── answer + sources + scores ◄── refusal normalised to the exact required sentence
```

### How hallucinations are limited (three layers)

1. **Relevance gate** – if the best FAISS similarity is below the *minimum similarity* (default `0.30`), the bot refuses
   immediately and never calls the LLM.
2. **Grounded prompt** – the system prompt says: *answer using only the retrieved context; if it does not contain the
   answer, reply with the exact refusal sentence; do not invent facts*. Temperature is `0`. The LLM receives nothing
   except the 3 retrieved records and the question (no chat history, no outside data).
3. **Output normalisation** – if the model produces the refusal in any wording or with extra text, the app replaces it with
   the exact required sentence.

No prompt can make an LLM 100 % hallucination-proof; that is why the UI always shows the retrieved sources next to every answer so you can verify it.

## 3. Technologies

Python 3.10/3.11 · Pandas · Sentence Transformers (`all-MiniLM-L6-v2`) · FAISS (`faiss-cpu`) · Groq API
(`llama-3.3-70b-versatile` by default, `llama-3.1-8b-instant` selectable) · Streamlit · python-dotenv · pytest · Git/GitHub

## 4. Project structure

```
college_faq_rag_chatbot/
├── app.py                      # Streamlit chat UI
├── rag_engine.py               # dataset loading, embeddings, FAISS, retrieval, Groq, grounding logic
├── data/college_faq.csv        # 36 fictional demo FAQ records (id, question, answer)
├── requirements.txt
├── .env.example                # template for your API key (copy to .env)
├── .gitignore                  # keeps .env, venvs and caches out of Git
├── pytest.ini
├── README.md
├── TEST_REPORT_TEMPLATE.md     # 14 questions with expected answers; fill in the actual results
└── tests/
    ├── conftest.py             # offline test helpers (fake embedder + fake LLM)
    ├── test_rag_engine.py      # unit tests for cleaning, validation, FAISS, retrieval, grounding, Groq errors
    ├── test_app.py             # UI tests with Streamlit AppTest
    ├── test_evaluation.py      # checks the evaluation set + report generator
    ├── eval_questions.csv      # 5 factual + 5 paraphrased + 4 out-of-dataset questions
    └── run_evaluation.py       # runs the evaluation questions through the REAL pipeline
```

## 5. Installation (Windows + VS Code)

### Prerequisites
* **Python 3.10 or 3.11** from <https://www.python.org/downloads/> (tick **“Add python.exe to PATH”**)
* **VS Code** with the *Python* extension
* A free **Groq API key**: <https://console.groq.com/keys>
* Internet on the first run (the ~90 MB embedding model is downloaded once and cached on your machine)

### Steps
1. Extract the ZIP and open the `college_faq_rag_chatbot` folder in VS Code (**File → Open Folder**).
2. Open a terminal in VS Code (**Terminal → New Terminal**, PowerShell).

### Create and activate a virtual environment
```powershell
py -3.11 -m venv venv          # use -3.10 if that is the version you have installed
venv\Scripts\Activate.ps1
```
If PowerShell blocks the script ("running scripts is disabled"), run this once, then activate again:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```
(Using Command Prompt instead? Activate with `venv\Scripts\activate.bat`.)

In VS Code press **Ctrl+Shift+P → “Python: Select Interpreter”** and choose the interpreter inside `venv`.

### Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This installs PyTorch (a large download, a few hundred MB), so the first install can take several minutes.

## 6. API key configuration

```powershell
copy .env.example .env
notepad .env
```
Replace `your_groq_api_key_here` with your real key and save:
```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
```
* The key is read from the environment; it is **never hard-coded**, and `.env` is excluded by `.gitignore`.
* Optional settings in `.env`: `GROQ_MODEL`, `EMBEDDING_MODEL`, `MIN_SIMILARITY`.
* Restart the app after changing `.env`.

## 7. Running the project

```powershell
streamlit run app.py
```
The browser opens at <http://localhost:8501>. The first start downloads the embedding model and builds the FAISS index
(shown as a spinner); later starts are fast.

**Using the app**
* Type a question, or click a sample question in the sidebar.
* Expand **📚 Retrieved sources** under each answer to see the 3 retrieved records and their similarity scores.
* Sidebar: choose the Groq model, tune the minimum-similarity threshold, hide sources, or clear the conversation.
* Conversation history is kept for the browser session and displayed in the chat. Each question is answered independently
  (history is *not* sent to the LLM, in line with the assignment rule that only the retrieved context plus the question
  go to the model). So ask self-contained questions, e.g. “What is the hostel fee?” rather than “And its fee?”.

## 8. Testing

### Automated tests (no API key, no internet, no model download needed)
```powershell
python -m pytest -q
```
These use a small offline stand-in for the embedding model and a fake LLM, so they verify the **code** (cleaning,
validation, FAISS search, prompt contents, refusal logic, Groq error handling, UI behaviour). They do **not** measure the quality of the real
embedding model or the real Llama answers.

### Real evaluation for your test report
```powershell
python tests/run_evaluation.py
```
This asks the 14 questions in `tests/eval_questions.csv` using the real model and Groq, and writes
`tests/TEST_REPORT_GENERATED.md` with the actual answers. Read every row yourself and complete the last column; then copy
the results into `TEST_REPORT_TEMPLATE.md` (or submit the generated file). Take screenshots from the running app for the assignment.

### Tuning the threshold
The default `0.30` is a reasonable starting value for `all-MiniLM-L6-v2` but it was **not calibrated on real model output
in this project's build environment**. If valid questions are refused, lower it (e.g. `0.25`); if unrelated questions reach
the LLM, raise it (e.g. `0.40`). Use the sidebar slider and the displayed similarity scores to find a good value, then set
`MIN_SIMILARITY` in `.env`.

## 9. Using your own dataset

Replace `data/college_faq.csv` (or point `build_engine(dataset_path=...)` to another file) with a CSV or JSON file that has the
columns `id`, `question`, `answer`. Rows with empty values and duplicate questions are removed automatically.

## 10. Uploading to GitHub

1. Create an empty repository on <https://github.com/new> (no README, no .gitignore – this project already has them).
2. In the VS Code terminal, inside the project folder:
```powershell
git init
git add .
git status                       # make sure .env and venv/ are NOT listed
git check-ignore -v .env         # should print a .gitignore rule
git commit -m "Initial commit: College FAQ RAG chatbot"
git branch -M main
git remote add origin https://github.com/<your-username>/college-faq-rag-chatbot.git
git push -u origin main
```
3. If you ever commit your API key by accident, **revoke it immediately** in the Groq console and create a new one.

## 11. Troubleshooting

| Problem | Fix |
|---------|-----|
| “GROQ_API_KEY is not set” | Create `.env` from `.env.example`, paste the key, restart the app. |
| “Groq rejected the API key” | The key is wrong or revoked; create a new one in the Groq console. |
| “Model … was not found” | Groq rotates models. Set `GROQ_MODEL` in `.env` to a current model from <https://console.groq.com/docs/models>. |
| Rate-limit message | Wait a minute (free tier limits) or switch to `llama-3.1-8b-instant` in the sidebar. |
| Embedding model fails to load | Check your internet connection on the first run (or a proxy/firewall blocking huggingface.co). |
| `pip install` fails on `faiss-cpu` | Use 64-bit Python 3.10/3.11 and upgrade pip (`python -m pip install --upgrade pip`). |
| Valid questions are refused | Lower the minimum-similarity slider (section 8). |

## 12. Future enhancements

* Upload-your-own-dataset in the UI and chunking of long answers
* Persist the FAISS index to disk to skip re-embedding at startup
* Hybrid search (BM25 + embeddings) and a cross-encoder re-ranker
* Conversation-aware query rewriting for follow-up questions
* Streaming answers, multiple LLM providers (Ollama / Hugging Face) and a model comparison page
* An automatic evaluation page (retrieval hit-rate@k, answer faithfulness scoring)
* Docker image and Streamlit Community Cloud deployment (store the key in Streamlit secrets)

## 13. What was and was not verified when this project was built

* ✅ Ran: 43 automated tests (pass on both a recent and an older dependency set), a headless Streamlit server start, and UI tests with Streamlit AppTest.
* ❌ Not run in the build environment (no access to Hugging Face or Groq): the real `all-MiniLM-L6-v2` embeddings and live Groq calls.
  The first end-to-end run happens on your machine – use `python tests/run_evaluation.py` to produce real results.
* Build tests ran on Python 3.12; the dependency ranges are written for Python 3.10–3.12.

## License / disclaimer
Educational project. The dataset is fictional demonstration data.
