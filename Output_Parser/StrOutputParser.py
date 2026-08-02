from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import dotenv_values

env_value = dotenv_values("../app.env")
openai_api_key = env_value["OPENAI_API_KEY"]

llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

prompt = ChatPromptTemplate.from_messages([
    ("system","You are an English teacher."),
    ("human","Translate this sentence to English. {text}")
])

parser = StrOutputParser()

chain = prompt | llm | parser

response = chain.invoke({
    "text":"البرمحة سهلة للغاية."
})

print(response)
print(type(response))
