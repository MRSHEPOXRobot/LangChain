from pydantic import BaseModel,Field
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import dotenv_values
from langchain_core.output_parsers import PydanticOutputParser

class Student(BaseModel):
    name:str = Field(description="name of student")
    age:int = Field(description="age of student")
    university: str = Field(description="university of student")

parser = PydanticOutputParser(
    pydantic_object=Student
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Extract the information.

        {format_instructions}
        """
    ),
    (
        "human", "{text}"
    )
])
prompt = prompt.partial(
    format_instructions=parser.get_format_instructions()
)

env_value = dotenv_values("../app.env")
openai_api_key = env_value["OPENAI_API_KEY"]

llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

chain = prompt | llm | parser

response = chain.invoke({
    "text": "Ahmed is 22 years old and studies at New Mansoura University."
})
# تقدر تتعامل معاه كـ Object:
print(response)
print(response.name)
print(response.age)
print(response.university)
print(type(response))

print(response.model_dump())        # dict
print(response.model_dump_json())   # JSON

# وده من أهم مميزات PydanticOutputParser: بدل ما ترجع String أو JSON وتعمل Parsing يدويًا، بترجع لك Object جاهز من نوع الـ Pydantic model.