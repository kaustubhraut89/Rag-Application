from langchain_community.document_loaders import WebBaseLoader

# url = "https://skillpilots.com/"

data = WebBaseLoader("https://claude.com/product/claude-code")

docs = data.load()

print(docs[0].page_content)  # ✅ docs, not data