import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load FAQs from JSON file
with open("faq_data.json", "r") as file:
    faq_data = json.load(file)

questions = list(faq_data.keys())
answers = list(faq_data.values())

# Vectorize the questions
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

def get_response(user_input):
    user_input = user_input.lower().strip()
    user_vec = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_vec, question_vectors)
    best_match_idx = np.argmax(similarities)

    if similarities[0][best_match_idx] > 0.5:
        return answers[best_match_idx]
    else:
        return "Sorry, I couldn't understand your question. Please contact HR."
