from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import load_documents

filePath = "data/pdf/Interview_Questions.pdf"
def split_documents(docs):
    text_Spiltter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=60)
    texts = text_Spiltter.split_documents(docs)
    return texts
    
if __name__ == "__main__":
    docs = load_documents(filePath)
    texts = split_documents(docs)