import json
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
with open("data.json") as f:
    data = json.load(f)

questions = data["questions"]
answers = data["answers"]

# ✅ Validate data integrity
assert len(questions) == len(answers), "Mismatch between questions and answers in data.json!"

GREETINGS = {"hi", "hello", "hey", "good morning", "good evening", "howdy"}

def preprocess(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    return " ".join(text.split())

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)

def get_response(user_input):
    user_input = preprocess(user_input)

    # ✅ Expanded greeting check
    if user_input in GREETINGS:
        return "Hello! How can I help you with college-related questions?"

    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()

    # ✅ Returns None cleanly — app.py will fall back to AI
    if similarity[0][index] < 0.3:
        return None

    return answers[index]
