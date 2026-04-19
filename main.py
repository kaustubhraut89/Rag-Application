from dotenv import load_dotenv   
from langchain_mistralai import ChatMistralAI  
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

data = PyPDFLoader("documentloaders/GRU.pdf")
docs = data.load() 

template = ChatPromptTemplate.from_messages(
    [("system", "You are a Well educated Ai that summarise text"),
     ("human", "{data}")]
)

model = ChatMistralAI(model="mistral-small-2506")

prompt = template.format_messages(data=docs)

result = model.invoke(prompt)

print(result.content)