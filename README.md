# SCoRe

**SCoRe: A Search-Critique-Orchestrated Framework for Autonomous Research Report Generation using LangChain LCEL**

SCoRe turns a research question into a structured report through a four-stage, multi-agent workflow:

1. **Search** — discovers recent web sources with Tavily.
2. **Read** — extracts deeper context from a selected source.
3. **Write** — drafts an evidence-led report with citations and limitations.
4. **Critique** — reviews the report, explains its score, and identifies improvements.

The interactive Streamlit workspace shows pipeline progress, research evidence, the generated report, and the critic's review.

## Setup

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Google Gemini and Tavily API keys. Keep `.env` private; it is excluded from Git.

## Run

```powershell
streamlit run app.py
```
