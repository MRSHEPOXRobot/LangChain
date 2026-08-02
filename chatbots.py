from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)
from dotenv import dotenv_values
env_value = dotenv_values("app.env")
openai_api_key = env_value["OPENAI_API_KEY"]


llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

messages = [
    SystemMessage(
        content="You are an expert AI engineer."
    ),
    HumanMessage(
        content="What is Retrieval-Augmented Generation?"
    ),
    AIMessage(
        content="RAG combines an LLM with external knowledge retrieval."
    ),
    HumanMessage(
        content="Can you explain it with an example?"
    )
]

response = llm.invoke(messages)

print(response.content)