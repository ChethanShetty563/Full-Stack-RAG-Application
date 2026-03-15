from langchain_community.document_loaders import PyPDFLoader

# filePath = "data/pdf/Interview_Questions.pdf"
def load_documents(filePath):
    loader = PyPDFLoader(filePath)
    return loader.load()


    