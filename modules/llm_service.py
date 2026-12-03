
# modules/llm_service.py

import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

from langchain_core.messages import HumanMessage, AIMessage

from agents.analyst_agent import SYSTEM_PROMPT
from modules.analysis_tools import build_analysis_tools


def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))

        return "\n".join(parts)

    return str(content)


class LLMService:

    @staticmethod
    def ask_question(
        df,
        question,
        history=None,
        output_store=None
    ):

        if output_store is None:
            output_store = {}

        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError(
                "GOOGLE_API_KEY is missing. "
                "Add your Gemini API key to the .env file."
            )

        model_name = os.getenv(
            "GEMINI_MODEL",
            "gemini-2.5-flash"
        )

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0
        )

        tools = build_analysis_tools(
            df,
            output_store
        )

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT
        )

        messages = []

        # Accept only text-based conversation history.
        for item in (history or [])[-10:]:

            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content")

            if not isinstance(content, str):
                continue

            content = content[:4000]

            if role == "user":
                messages.append(HumanMessage(content=content))

            elif role == "assistant":
                messages.append(AIMessage(content=content))

        messages.append(
            HumanMessage(content=question)
        )

        response = agent.invoke({
            "messages": messages
        })

        final_message = response["messages"][-1]

        answer = extract_text(
            final_message.content
        )

        return {
            "answer": answer,
            "chart": output_store.get("chart"),
            "table": output_store.get("table")
        }
