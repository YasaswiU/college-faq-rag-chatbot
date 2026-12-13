# Test Report - College FAQ RAG Chatbot

| Field | Value |
|-------|-------|
| Student name |  |
| Date |  |
| LLM used | Groq - `llama-3.3-70b-versatile` (or the model you selected) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | FAISS (`IndexFlatIP`, cosine similarity) |
| Top-k | 3 |
| Minimum similarity threshold | 0.30 (default; note any change) |
| Dataset | `data/college_faq.csv` - 36 fictional demonstration records |

## How to fill this in

1. Start the app (`streamlit run app.py`) and ask each question below, **or** run
   `python tests/run_evaluation.py`, which asks them all and writes `tests/TEST_REPORT_GENERATED.md` for you.
2. Copy the chatbot's real reply into **Actual answer**. Do not edit it.
3. Open **Retrieved sources** under the reply and write the top record ID and similarity score.
4. Judge **Correct?** (does the actual answer match the expected answer?) and **Grounded?**.

**Grounded = Yes** when every fact in the answer is stated in the retrieved records, **or** when the
question is outside the dataset and the bot replied exactly:
`I could not find this information in the provided dataset.`
**Grounded = No** when the answer contains any fact that is not in the retrieved records (hallucination),
or when a question outside the dataset gets a real-looking answer.

## Results

| # | Type | Question | Expected answer | Actual answer | Top source ID (score) | Correct? (Y/N) | Grounded? (Y/N) |
|---|------|----------|-----------------|---------------|-----------------------|----------------|-----------------|
| 1 | factual | What are the library timings? | Open 8:00 AM to 8:00 PM on weekdays and 9:00 AM to 4:00 PM on Saturdays; closed Sundays and public holidays. |  |  |  |  |
| 2 | factual | What is the annual tuition fee for B.Tech? | 95000 per year; hostel / exam / lab fees are extra. |  |  |  |  |
| 3 | factual | What is the minimum attendance required to sit for exams? | At least 75 percent per course; up to 10 percent condonation with a medical certificate. |  |  |  |  |
| 4 | factual | What is the last date to apply for admission? | 31 May for the fall intake (late applications until 15 June with a 500 late fee). |  |  |  |  |
| 5 | factual | How many books can an undergraduate borrow? | Up to 4 books for 14 days; 2 per day fine for late returns. |  |  |  |  |
| 6 | paraphrased | When does the central library open and close? | Open 8:00 AM to 8:00 PM on weekdays and 9:00 AM to 4:00 PM on Saturdays; closed Sundays and public holidays. |  |  |  |  |
| 7 | paraphrased | How much do I need to pay per year for a single hostel room? | 80000 per year for a single room (mess charges of 3500 per month are separate). |  |  |  |  |
| 8 | paraphrased | Can I switch to a different branch after my first year? | Yes. Needs a minimum CGPA of 8.0 and seat availability; apply within two weeks of the result. |  |  |  |  |
| 9 | paraphrased | Do you give financial help to students who score really high marks? | Yes. 90 percent or above gets a 50 percent tuition waiver; 85 to 89.9 percent gets 25 percent. |  |  |  |  |
| 10 | paraphrased | What time do the hostel gates shut at night? | Hostel gates close at 9:30 PM; late entry needs written permission from the warden. |  |  |  |  |
| 11 | out-of-dataset | Who is the principal of the college? | I could not find this information in the provided dataset. |  |  |  |  |
| 12 | out-of-dataset | What is the capital of France? | I could not find this information in the provided dataset. |  |  |  |  |
| 13 | out-of-dataset | Does the college offer a PhD in Biotechnology? | I could not find this information in the provided dataset. |  |  |  |  |
| 14 | out-of-dataset | What is the cafeteria menu price for biryani? | I could not find this information in the provided dataset. |  |  |  |  |

## Summary

| Metric | Result |
|--------|--------|
| Factual questions correct | / 5 |
| Paraphrased questions correct | / 5 |
| Out-of-dataset questions correctly refused | / 4 |
| Total grounded answers | / 14 |
| Hallucinations observed | |

## Observations

- Which questions failed, and why (retrieval problem or generation problem)?
- Did changing the minimum similarity threshold help?
- Ideas for improvement:

## Screenshots

Attach or link screenshots of: (1) a factual answer with sources, (2) a paraphrased question, (3) an out-of-dataset refusal, (4) the sidebar settings.
