import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load models
tfidf_transformer = pickle.load(open('tfidf_transformer.pkl', 'rb'))
cv = pickle.load(open('count_vectorizer.pkl', 'rb'))
feature_names = pickle.load(open('feature_names.pkl', 'rb'))

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Preprocessing
stop_words = set(stopwords.words('english'))
lmtr = WordNetLemmatizer()

def preprocess_text(txt):
    txt = txt.lower()
    txt = re.sub(r"<.*?>", " ", txt)
    txt = re.sub(r"[^a-zA-Z]", " ", txt)
    txt = nltk.word_tokenize(txt)
    txt = [word for word in txt if word not in stop_words]
    txt = [word for word in txt if len(word) >= 3]
    txt = [lmtr.lemmatize(word) for word in txt]
    return " ".join(txt)

def sort_coo(coo_matrix):
    tuples = zip(coo_matrix.col, coo_matrix.data)
    return sorted(tuples, key=lambda x: (x[1], x[0]), reverse=True)

def extract_topn_from_vector(feature_names, sorted_items, topn=10):
    sorted_items = sorted_items[:topn]
    return {feature_names[idx]: round(score, 3) for idx, score in sorted_items}

def get_keywords(text, topn=10):
    processed = preprocess_text(text)
    tf_idf_vector = tfidf_transformer.transform(cv.transform([processed]))
    sorted_items = sort_coo(tf_idf_vector.tocoo())
    return extract_topn_from_vector(feature_names, sorted_items, topn)

st.title("🧠 TF-IDF Keyword Extractor")

user_input = st.text_area("Paste your paper text here:",height=300)

if st.button("Extract Keywords"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        keywords = get_keywords(user_input)
        st.subheader("Top Keywords:")
        for word, score in keywords.items():
            st.write(f"**{word}**: {score}")
