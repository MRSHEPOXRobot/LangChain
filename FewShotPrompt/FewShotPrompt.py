examples = [
    {
        "arabic": "مرحبا",
        "english": "Hello"
    },
    {
        "arabic": "شكرا",
        "english": "Thank you"
    },
    {
        "arabic": "صباح الخير",
        "english": "Good morning"
    }
]

from langchain_core.prompts import PromptTemplate

example_prompt = PromptTemplate.from_template(
    """
    Arabic:
    {arabic}
    
    English:
    {english}
    """
)

from langchain_core.prompts import FewShotPromptTemplate

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="""
Arabic:
{input}

English:
""",
    input_variables=["input"]
)

prompt = few_shot_prompt.format(
    input="كيف حالك"
)

print(prompt)

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

env_value = dotenv_values("../app.env")
openai_api_key = env_value["OPENAI_API_KEY"]

llm = ChatOpenAI(
    model = "gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

response = llm.invoke(prompt)

print(response.content)