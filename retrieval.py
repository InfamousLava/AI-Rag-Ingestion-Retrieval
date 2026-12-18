from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pymongo import MongoClient
from langchain_mongodb import MongoDBAtlasVectorSearch

api_key = ""
client = MongoClient("", tlsAllowInvalidCertificates=True)

embeddings_model = OpenAIEmbeddings(api_key=api_key)
db = client["LDRPRag"]
collection = db["textDoc"]

vector_store = MongoDBAtlasVectorSearch(
    collection=collection,  
    embedding=embeddings_model,
    index_name="index_vector"
    )

query = "What are the qualifications of aryan?"

ans = vector_store.similarity_search(query=query, k=3)
print(ans)
context = " ".join(doc.page_content for doc in ans)
print("Context:", context)

prompt = f""" answer based on following context only.
if answer is nto found in the context say you don't know.
Context: {context}
Question: {query}
"""

llm = ChatOpenAI(
    model = "gpt-4.1-mini",
    api_key=api_key
    )
response = llm.invoke(prompt)
print("Answer:", response.content)