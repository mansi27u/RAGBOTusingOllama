import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders  import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_community.llms import Ollama

#step1 : page configuration
st.set_page_config(page_title="C++ RAG chatbot", layout ="wide",)
st.title("⚪C++ RAG Chatbot using ollama")
st.write("Ask questions about C++ programming")

#step2 : Load environment variables
load_dotenv()

#step3: use cache(important for performance) to load and process document
@st.cache_resource
#streamlit decorator -  run this functions only once, not every refresh
#very important for embeddings + FAISS speed

#MAIN RAG PIPELINE
def load_vectorstores():

    #load_documents
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    #split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    final_docs = text_splitter.split_documents(documents)

    #create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    #create FAISS vectorstore
    db = FAISS.from_documents(final_docs, embeddings)

    return db

db = load_vectorstores()

#extra step - load LLM (Ollama)
llm = Ollama("model= gemma2:2b")

#last step input chat interface
user_question = st.text_input("ask the question about C++:")

if user_question:
    with st.spinner("Thinking....."):
        docs = db.similarity_search(user_question)

        #combine context (construction)
        # 1.extract text from retrieve documents
        # 2.joins them in 2 single strings 
        # 3.this becomes context of llms

        context = "\n".join([doc.pagecontent for doc in docs])

        #prompt engineering
        prompt = f"""
        Answer the question using only the context below.

        Context :
        {context}

        Question : 
        {user_question}

        Answer :
        """

        #created structured prompts
        #1.provide context
        #2.provide question
        #3.ask for answer

        #this is how hallucinaions is reduced

        response = llm.invoke(prompt)
        st.subheader("Answer : ")
        st.write(response)
