import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ---------------- FAQ DATA ----------------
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

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------------- CUSTOM CSS (COLOURFUL UI) ----------------
st.markdown("""
<style>

/* Animated gradient background */
.stApp {
    background: linear-gradient(-45deg, #ff6a00, #ee0979, #2193b0, #6dd5ed);
    background-size: 400% 400%;
    animation: gradientBG 10s ease infinite;
}

/* Background animation */
@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Title */
h1 {
    color: white;
    text-align: center;
    font-size: 40px;
    text-shadow: 2px 2px 10px black;
}

/* Input box */
.stTextInput>div>div>input {
    background-color: #ffffff;
    color: black;
    border-radius: 12px;
    padding: 10px;
    font-size: 16px;
}

/* Button styling */
.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    background: linear-gradient(to right, #ff512f, #dd2476);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border: none;
    transition: 0.3s;
}

/* Button hover effect */
.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(to right, #24c6dc, #514a9d);
}

/* Chat box */
.chat-box {
    background: rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(10px);
    padding: 18px;
    border-radius: 15px;
    color: white;
    margin-top: 20px;
    font-size: 18px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.3);
}

/* Warning text */
.stAlert {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🤖 AI FAQ Chatbot")
st.write("Ask AI & Python related questions in a smart way 💬")

# ---------------- INPUT ----------------
user_question = st.text_input("💬 Enter your question")

# ---------------- BUTTON ----------------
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

        # ---------------- OUTPUT ----------------
        st.markdown(f"""
        <div class="chat-box">
        🤖 <b>Bot:</b> {response}
        </div>
        """, unsafe_allow_html=True)




    
