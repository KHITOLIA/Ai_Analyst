import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agents.analyst_agent import SYSTEM_PROMPT
from modules.analysis_tools import build_analysis_tools

load_dotenv()


def extract_text(content):
    """Normalize LangChain message content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)
    return str(content)


class LLMService:
    @staticmethod
    def ask_question(df, question, history=None, output_store=None):
        if output_store is None:
            output_store = {}

        # Each request must return only artifacts created during that request.
        output_store.pop("chart", None)
        output_store.pop("table", None)

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Add your Gemini API key "
                "to the .env file and restart Flask."
            )

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=api_key,
        )

        tools = build_analysis_tools(df, output_store)
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
        )

        messages = []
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

        messages.append(HumanMessage(content=question))
        response = agent.invoke({"messages": messages})

        # Find the last assistant message, not a tool response.
        final_message = next(
            (
                message for message in reversed(response.get("messages", []))
                if getattr(message, "type", None) == "ai"
                and not getattr(message, "tool_calls", None)
            ),
            None,
        )
        if final_message is None:
            raise RuntimeError("The AI agent did not return a final answer.")

        answer = extract_text(final_message.content).strip()
        if not answer:
            answer = "The analysis completed, but the model returned an empty response."

        return {
            "answer": answer,
            "chart": output_store.get("chart"),
            "table": output_store.get("table"),
        }
