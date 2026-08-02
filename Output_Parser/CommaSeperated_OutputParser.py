from dotenv import dotenv_values
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser

env_value = dotenv_values("../app.env")
openai_api_key = env_value["OPENAI_API_KEY"]

llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Return only comma separated values.
        """
    ),
    (
        "human",
        "Give me 5 programming languages."
    )
])


parser = CommaSeparatedListOutputParser()

print("Get Format Instruction: ",parser.get_format_instructions(),'\n')

chain = prompt | llm | parser

response = chain.invoke({})

print(response)




