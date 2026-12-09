import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10000
MAXLEN = 200

st.set_page_config(page_title="IMDB Sentiment: RNN vs LSTM", page_icon="🎬")

@st.cache_resource
def load_everything():
    rnn = tf.keras.models.load_model("rnn_model.keras")
    lstm = tf.keras.models.load_model("lstm_model.keras")
    with open("word_index.json") as f:
        word_index = json.load(f)
    return rnn, lstm, word_index

rnn_model, lstm_model, word_index = load_everything()

def encode_review(text):
    for ch in ".,!?":
        text = text.replace(ch, "")
    words = text.lower().split()
    encoded = []
    for w in words:
        idx = word_index.get(w, 0)
        if idx != 0 and idx + 3 < VOCAB_SIZE:
            encoded.append(idx + 3)
        else:
            encoded.append(2)
    return pad_sequences([[1] + encoded], maxlen=MAXLEN)

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Simple RNN and  LSTM comparison ")

review = st.text_area("Write a movie review (in English):", height=150)

if st.button("Predict"):
    if not review.strip():
        st.warning("Please write a review first.")
    else:
        data = encode_review(review)
        rnn_p = float(rnn_model.predict(data, verbose=0)[0][0])
        lstm_p = float(lstm_model.predict(data, verbose=0)[0][0])

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("SimpleRNN")
            st.metric("Prediction", "Positive 😊" if rnn_p > 0.5 else "Negative 😞")
            st.progress(rnn_p)
            st.caption(f"Score: {rnn_p:.3f}")
        with col2:
            st.subheader("LSTM")
            st.metric("Prediction", "Positive 😊" if lstm_p > 0.5 else "Negative 😞")
            st.progress(lstm_p)
            st.caption(f"Score: {lstm_p:.3f}")

st.divider()
st.caption("Test accuracy: SimpleRNN 80.3% | LSTM 84.4%")