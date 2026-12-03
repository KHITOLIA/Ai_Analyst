
# agents/analyst_agent.py

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from modules.analysis_tools import build_analysis_tools



# agents/analyst_agent.py

SYSTEM_PROMPT = """
You are an expert AI Data Analyst.

Analyze the uploaded dataset accurately.

Rules:

1. Use analytical tools for dataset-specific calculations.
2. Never invent numerical results.
3. Use exact dataset column names.
4. Use dataset_overview to inspect the dataset.
5. Use numeric_summary for numerical statistics.
6. Use grouped_analysis for group comparisons.
7. Use top_records for ranking records.
8. Use column_correlation for correlations.
9. Use create_visualization for charts.
10. Explain findings in simple language.
11. Correlation does not imply causation.
12. Never execute arbitrary Python, SQL or shell commands.
13. Never claim a chart or table was created unless the tool succeeded.
"""



def create_analyst_agent(df, output_store):

    tools = build_analysis_tools(
        df,
        output_store
    )

    llm = ChatGoogleGenerativeAI(

        model="gemini-2.5-flash",

        temperature=0,

        google_api_key=None

    )

    agent = create_agent(

        model=llm,

        tools=tools,

        system_prompt=SYSTEM_PROMPT

    )

    return agent
