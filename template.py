from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from dotenv import dotenv_values
env_value = dotenv_values("app.env")
openai_api_key = env_value["OPENAI_API_KEY"]


llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=500
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an expert in {domain}.
            Your experience level is {level}.
            Always answer in {language}.
            """
        ),
        (
            "human",
            """
            My name is {name}.
            My question is:
            {question}
            """
        )
    ]
)

chain = prompt | llm

response = chain.invoke(
    {
        "domain" : "Machine Learning",
        "level" : "Senior",
        "language": "Arabic",
        "name": "Ahmed",
        "question": "Explain the difference between RAG and Fine-tuning."
    }
)

print(response.content)