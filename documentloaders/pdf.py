from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

data = PyPDFLoader("documentloaders/Deep learning book.pdf")

text_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=1000,
    chunk_overlap=200
)

docs = data.load()
chunks = text_splitter.split_documents(docs)  # ✅ split into chunks

embeddings = MistralAIEmbeddings(model = "mistral-embed")

# ✅ Store in FAISS vector DB
vector_store = FAISS.from_documents(chunks, embeddings)

# ✅ Save to disk
vector_store.save_local("faiss_index")

print(f"✅ Stored {vector_store.index.ntotal} vectors in FAISS!")