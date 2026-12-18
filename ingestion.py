from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pymongo import MongoClient

api_key = ""
text_loader = TextLoader("example.txt")
text_documents = text_loader.load()

pdf_loader = PyPDFLoader("resume.pdf")
pdf_docs = pdf_loader.load()

documents = text_documents + pdf_docs

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
    )

docs = text_splitter.split_documents(documents)
embeddings_model = OpenAIEmbeddings(api_key=api_key)
client = MongoClient("", tlsAllowInvalidCertificates=True)

db = client["LDRPRag"]
collection = db["textDoc"]

for doc in docs:
    embedding = embeddings_model.embed_query(doc.page_content)
    document_data = {
        "text": doc.page_content,
        "embedding": embedding,
        "metadata": doc.metadata
    }
    collection.insert_one(document_data)

print("Documents ingested and stored in mongoDB.")
