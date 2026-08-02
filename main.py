#pip install -U langchain
#pip install -U langchain-community
#pip install -U langchain-openai
#pip install -q --upgrade bitsandbytes
#pip install -q --upgrade transformers accelerate
#pip install sentencepiece
#pip install -U python-dotenv
#pip install -U langchain-huggingface

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

env_value = dotenv_values("app.env")
openai_api_key = env_value["OPENAI_API_KEY"]


prompt = """
Suggest 2 ways to lose my weight.
""".strip()
chat = ChatOpenAI(
    model="openai/gpt-4.1-mini",
    api_key=openai_api_key,
    base_url="https://openrouter.ai/api/v1",
    max_tokens=200,
)

response = chat.invoke(prompt)
print(response.content)


#Hugging Face

from transformers import (AutoTokenizer, AutoModelForCausalLM, pipeline,BitsAndBytesConfig)
# BitsAndBytesConfig # علشان حجم الموديل بيبقى كبير على ال GPU  ف من شأنه تقليل حجم الموديل في الميموري.
import torch

from langchain_huggingface import HuggingFacePipeline

#model_id = "h2oai/h2ogpt-gm-oasst1-en-2048-open-llama-3b"
model_id = "Qwen/Qwen2.5-3B-Instruct" 

tokenizer = AutoTokenizer.from_pretrained(model_id) 

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config, # لتقليل حجم الموديل في الميموري
    device_map="auto" 
)

hf_pipeline = pipeline('text-generation',model=base_model,tokenizer = tokenizer,max_new_tokens = 256 )

llm = HuggingFacePipeline(pipeline=hf_pipeline) # instance can talk with open source Large language model.

prompt1 = "Give me a short introduction to large language model."
prompt2 = "Give me a short introduction to Machine Learning."

llm_resutls = llm.generate([prompt1,prompt2])
print(llm_resutls.generations[0]) # print result of prompt1
print(llm_resutls.generations[1]) # print result of prompt2
print(llm_resutls.generations[1][0].text) # print text(str) result of prompt2
print(llm_resutls.llm_output) #print total_tokens and info about model




messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt1}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print(text)
