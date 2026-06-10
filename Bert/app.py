import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras import layers
import numpy as np


# Sample Dataset
texts = [
    "i love this movie",
    "this movie is fantastic",
    "this product is amazing",
    "the service was excellent",

    "i hate this movie",
    "this movie is terrible",
    "the service was bad",
    "the food was awful",

    "this movie is not good",
    "this product is not good",
    "the service is not satisfactory",
    "i am not happy",

    "this movie is very bad",
    "the food is disgusting",
    "i am disappointed",
]

labels = [
    1,1,1,1,
    0,0,0,0,
    0,0,0,0,
    0,0,0
]

# Parameters

vocab_size = 5000
sequence_length = 20
embed_dim = 64
num_heads = 2
ff_dim = 128


# Vectorization

vectorizer = TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length
)

vectorizer.adapt(texts)

# Dataset


X = vectorizer(np.array(texts))
y = np.array(labels)

# Positional Embedding

class PositionalEmbedding(layers.Layer):

    def __init__(self, sequence_length, vocab_size, embed_dim):
        super().__init__()

        self.token_embeddings = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim
        )

        self.position_embeddings = layers.Embedding(
            input_dim=sequence_length,
            output_dim=embed_dim
        )

    def call(self, inputs):

        positions = tf.range(
            start=0,
            limit=tf.shape(inputs)[-1],
            delta=1
        )

        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)

        return embedded_tokens + embedded_positions

# Transformer Encoder

class TransformerEncoder(layers.Layer):

    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])

        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()

    def call(self, inputs):

        attention_output = self.attention(
            inputs,
            inputs
        )

        out1 = self.layernorm1(
            inputs + attention_output
        )

        ffn_output = self.ffn(out1)

        return self.layernorm2(
            out1 + ffn_output
        )

# Build BERT Model

inputs = layers.Input(shape=(sequence_length,))

x = PositionalEmbedding(
    sequence_length,
    vocab_size,
    embed_dim
)(inputs)

x = TransformerEncoder(
    embed_dim,
    num_heads,
    ff_dim
)(x)

x = layers.GlobalAveragePooling1D()(x)

x = layers.Dense(
    64,
    activation="relu"
)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train Once


@st.cache_resource
def train_model():

    model.fit(
        X,
        y,
        epochs=100,
        verbose=0
    )

    return model

bert_model = train_model()


# Streamlit UI


st.set_page_config(
    page_title="BERT Sentiment Analyzer",
    page_icon="🤖"
)

st.title("🤖 BERT Sentiment Analyzer")

st.write(
    "Analyze whether a sentence is Positive or Negative."
)

text = st.text_area(
    "Enter Text",
    height=120
)

if st.button("Analyze Sentiment"):

    if text.strip():

        vector = vectorizer(
            tf.constant([text])
        )

        prediction = bert_model.predict(
            vector,
            verbose=0
        )[0][0]

        st.subheader("Result")

        if prediction > 0.5:
            st.success(
                f"Positive Sentiment 😊 ({prediction:.2%})"
            )
        else:
            st.error(
                f"Negative Sentiment 😔 ({(1-prediction):.2%})"
            )

    else:
        st.warning(
            "Please enter some text."
        )