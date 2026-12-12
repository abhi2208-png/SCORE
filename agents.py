import json
import re
from typing import Any

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()


def build_llm():
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(message_content_to_text(part) for part in content)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        return json.dumps(content, ensure_ascii=False, default=str)
    if content is None:
        raise ValueError("The agent returned empty message content.")
    return str(content)


def agent_messages_to_text(messages: Any) -> str:
    if not messages:
        raise ValueError("The agent returned no messages.")

    tool_outputs = [
        message_content_to_text(message.content)
        for message in messages
        if getattr(message, "type", None) == "tool" and message.content
    ]
    final_output = message_content_to_text(messages[-1].content)
    if final_output and final_output not in tool_outputs:
        tool_outputs.append(final_output)
    return "\n\n".join(tool_outputs)


def build_search_agent():
    return create_agent(
        model=build_llm(),
        tools=[web_search],
    )


def build_reader_agent():
    return create_agent(
        model=build_llm(),
        tools=[scrape_url],
    )

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a careful academic research writer. Produce a polished, evidence-led
report for an informed general audience. Accuracy and traceability matter more than length."""),
    ("human", """Write a substantial research report using only the supplied research material.

Topic: {topic}

Research material:
{research}

Use this structure, with clear Markdown headings:
1. A specific, informative title
2. Executive summary: the question, main finding, and 2–3 key takeaways
3. Introduction and scope: define the question and what this report covers
4. Research approach: briefly describe the supplied search results and source material;
   do not imply that more sources were checked than are present
5. Key findings: at least three numbered, developed findings with inline source citations
   such as [1]. Cite only sources present in the supplied material
6. Analysis: explain how the findings connect, including meaningful context
7. Limitations: identify gaps, uncertainty, source limitations, or claims that need further
   verification; do not hide missing evidence
8. Conclusion: answer the research question directly
9. References: numbered entries matching the inline citations, using only titles and URLs
   supplied in the research material

Never invent facts, quotations, dates, source titles, or URLs. If the evidence is thin or
conflicting, say so plainly. Keep the report professional, readable, and specific."""),
])


def build_writer_chain():
    return writer_prompt | build_llm() | StrOutputParser()


critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Research material:
{research}

Report:
{report}

Evaluate the report's factual support, source traceability, completeness, and clarity.
Be strict and base every point on the supplied research and report; do not reward polished
writing in place of evidence.

Use a calibrated scale: 10 is exceptional and requires strong source triangulation and no
meaningful weaknesses; 9 is rare; 7–8 is strong with identifiable limitations; 5–6 is mixed
or thinly supported; 3–4 has major gaps; 0–2 is unreliable. This workflow deeply reads one
selected source and uses search snippets for others, so do not award a perfect score.

Respond in this exact format:

Score: X/10

Score rationale:
Explain the score with specific evidence from the report and research material.

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])


def calibrate_critic_text(review: str) -> str:
    score_match = re.search(r"(?im)^Score:\s*(\d+)\s*/\s*10\s*$", review)
    if not score_match:
        raise ValueError("Critic response must include a score in the format 'Score: X/10'.")

    score = int(score_match.group(1))
    if not 0 <= score <= 10:
        raise ValueError(f"Critic returned an invalid score: {score}/10.")
    if score < 10:
        return review

    calibrated = (
        review[:score_match.start(1)]
        + "9"
        + review[score_match.end(1):]
    )
    note = (
        "Calibration: capped at 9/10 because this workflow deeply reads one selected source "
        "and uses search snippets for the others; additional source triangulation is needed "
        "for a perfect score."
    )
    strengths_header = re.search(r"(?im)^Strengths:\s*$", calibrated)
    if strengths_header:
        return calibrated[:strengths_header.start()] + note + "\n\n" + calibrated[strengths_header.start():]
    return calibrated.rstrip() + "\n\n" + note


def build_critic_chain():
    return (
        critic_prompt
        | build_llm()
        | StrOutputParser()
        | RunnableLambda(calibrate_critic_text)
    )

