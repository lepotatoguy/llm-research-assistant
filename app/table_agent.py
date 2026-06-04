import pandas as pd
from langchain_anthropic import ChatAnthropic
from langchain_experimental.agents import create_pandas_dataframe_agent


def get_table_agent():
    df = pd.read_csv("data/leaderboard.csv")
    llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0,
        max_tokens=1024,
    )
    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df,
        verbose=True,
        allow_dangerous_code=True,
        agent_executor_kwargs={"handle_parsing_errors": True},
    )
    return agent


def query_table(question: str) -> str:
    agent = get_table_agent()
    result = agent.invoke({"input": question})
    return result["output"]
