examples = [
    {
        "project": "AI Resume Screener",
        "description": "An AI system that ranks resumes using LLMs and semantic search."
    },
    {
        "project": "Medical Chatbot",
        "description": "A healthcare assistant powered by Retrieval-Augmented Generation."
    }
]

from langchain_core.prompts import PromptTemplate

example_prompt = PromptTemplate.from_template(
    """
    Project:
    {project}

    Description:
    {description}
    """
)

from langchain_core.prompts import FewShotPromptTemplate

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="""
Project:
{project_name}

Description:
""",
    input_variables=["project_name"]
)

prompt = few_shot_prompt.format(
    project_name="Write a professional project description."
)

print(prompt)

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

env_value = dotenv_values("../app.env")
openai_api_key = env_value["OPENAI_API_KEY"]

llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

response = llm.invoke(prompt)

print(response.content)