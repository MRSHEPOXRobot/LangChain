from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from dotenv import dotenv_values

env_value = dotenv_values("../app.env")
openai_api_key = env_value["OPENAI_API_KEY"]

llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Extract the information.
     
        {format_instructions}
        """
    ),
    (
        "human","{text}"
    )
])
prompt = prompt.partial(
    format_instructions = parser.get_format_instructions()
)

chain = prompt | llm | parser

response = chain.invoke({
    "text":"Ahmed is 22 years old and lives in Cairo."
})

print(response)
print(type(response))
