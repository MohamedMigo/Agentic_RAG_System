import os
import pandas as pd
from docx import Document as DocxDocument
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_docx(file_path: str) -> list[Document]:
    doc = DocxDocument(file_path)
    full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return [Document(page_content=full_text, metadata={"source": os.path.basename(file_path)})]

def load_csv(file_path: str) -> list[Document]:
    df = pd.read_csv(file_path)
    text_data = df.to_string(index=False)
    return [Document(page_content=text_data, metadata={"source": os.path.basename(file_path)})]

def load_all_documents(data_dir: str) -> list[Document]:
    documents = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            file_path = os.path.join(root, file)
            ext = file.rsplit('.', 1)[-1].lower()
            
            if ext == 'pdf':
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
            elif ext == 'txt':
                loader = TextLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
            elif ext == 'docx':
                documents.extend(load_docx(file_path))
            elif ext == 'csv':
                documents.extend(load_csv(file_path))
    return documents

def get_document_chunks(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)