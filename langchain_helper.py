from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.2)

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text
  
def get_transcript(vidId,query):
  video_id = vidId #"Gfr50f6ZBvo" # only the ID, not full URL
  try:
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])

    # Flatten it to plain text
    transcript = " ".join([chunk.text for chunk in transcript_list])
    # print(transcript)
    
    #Text Splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,                 chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    #Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    #Retriever       
    retriever = vector_store.as_retriever(search_type="similarity",            search_kwargs={"k": 4})
    
    prompt = PromptTemplate(
        template="""
          You are a helpful assistant.
          Answer ONLY from the provided transcript context.
          If the context is insufficient, just say you don't know.

          {context}
          Question: {question}
        """,
        input_variables = ['context', 'question']
    )
    
    parallel_chain = RunnableParallel({
        'context': retriever | RunnableLambda(format_docs),
        'question': RunnablePassthrough()
    })
    
    parser = StrOutputParser()
    
    main_chain = parallel_chain | prompt | llm | parser
    result = main_chain.invoke(query)
    return result
    # main_chain.invoke('Can you summarize the video')
  
    
  except TranscriptsDisabled:
    print("No captions available for this video.")



