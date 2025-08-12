import streamlit as st
from langchain_helper import get_transcript

st.title("🎥 YouTube Transcript Q&A with Gemini")
st.write("Ask questions based on the transcript of a YouTube video.")

video_id = st.text_input("Enter YouTube Video ID (not full URL)")
question = st.text_area("Enter your question")

if st.button("Get Answer"):
    if video_id and question:
        with st.spinner("Fetching transcript and generating answer..."):
            answer = get_transcript(video_id, question)
            st.success("Answer:")
            st.write(answer)
    else:
        st.warning("Please enter both a video ID and a question.")
