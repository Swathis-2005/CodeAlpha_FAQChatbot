import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# FAQ Data
faq = {
    "what is ai": "AI stands for Artificial Intelligence.",
    "what is artificial intelligence": "Artificial Intelligence is the simulation of human intelligence by machines.",
    "what is python": "Python is a popular programming language.",
    "who developed python": "Python was developed by Guido van Rossum.",
    "what is machine learning": "Machine Learning is a subset of AI.",
    "what is streamlit": "Streamlit is a Python framework used to build web applications.",
    "what is chatbot": "A chatbot is a software application that interacts with humans.",
    "what is deep learning": "Deep Learning is an advanced type of machine learning.",
    "what is data science": "Data Science is the process of analyzing data.",
    "what is nlp": "NLP stands for Natural Language Processing."
}

questions = list(faq.keys())
answers = list(faq.values())

# Page Config
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

h1 {
    color: white;
    text-align: center;
}

.stTextInput>div>div>input {
    background-color: #262730;
    color: white;
    border-radius: 10px;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
    background-color: #4CAF50;
    color: white;
    font-size: 18px;
}

.chat-box {
    background-color: #262730;
    padding: 15px;
    border-radius: 10px;
    color: white;
    margin-top: 20px;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.title("🤖 AI FAQ Chatbot")

st.write("Ask AI & Python related questions")

# User Input
user_question = st.text_input("💬 Enter your question")

# Button
if st.button("🚀 Get Answer"):

    if user_question.strip() == "":
        st.warning("⚠ Please enter a question")

    else:

        all_questions = questions + [user_question.lower()]

        vectorizer = CountVectorizer().fit_transform(all_questions)

        vectors = vectorizer.toarray()

        similarity = cosine_similarity([vectors[-1]], vectors[:-1])

        index = np.argmax(similarity)

        score = similarity[0][index]

        if score < 0.2:
            response = "❌ Sorry, I don't know the answer."
        else:
            response = answers[index]

        # Chat style response
        st.markdown(f"""
        <div class="chat-box">
        🤖 <b>Bot:</b> {response}
        </div>
        """, unsafe_allow_html=True)