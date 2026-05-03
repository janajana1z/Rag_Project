#I work on "Chat with Your Notes (PDF/Text QA Assistant)"
#So i use in this project course about "Project Management",
#I name the pdf file "notes.pdf"

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import gradio as gr

#Load PDFLoad PDF
loader = PyPDFLoader("notes.pdf")
documents = loader.load()

#Split into Chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

#Create Embeddings and store it in vector database (ChromaDB)
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

persist_dir = "./chroma_db"

if os.path.exists(persist_dir) and os.listdir(persist_dir):
    db = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding
    )
else:
    db = Chroma.from_documents(
        chunks,
        embedding,
        persist_directory=persist_dir
    )
    db.persist()

#Retrieval
retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

#Connect to Ollama (LLM)
llm = Ollama(model="llama3")

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant.

Use ONLY the context below to answer.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
)
#RAG Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt}
)

#Lets use Gradio UI
def chat(message, history):
    result = qa.invoke({"query": message})
    return result["result"]

gr.ChatInterface(fn=chat).launch()

