
# 1. Import libraries
import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


# 2. Load the existing corpus
df = pd.read_csv("corpus.csv")

# Separate training and demonstration posts
train_data = df[df["split"] == "train"].copy()
demo_data = df[df["split"] == "demo"].copy()


# 3. Display dataset information
st.title("Malaysian History Classifier")

st.write(
    "This application classifies X posts "
    "into Relevant or Irrelevant Malaysian history content."
)

st.success("Corpus loaded successfully!")

st.write("Total posts:", len(df))
st.write("Training posts:", len(train_data))
st.write("Demonstration posts:", len(demo_data))

st.subheader("Corpus Preview")
st.dataframe(df)


# 4. Check dataset
if len(train_data) != 18:
    st.error("Training dataset must contain 18 posts.")
    st.stop()

if len(demo_data) != 2:
    st.error("Demonstration dataset must contain 2 posts.")
    st.stop()


# 5. Text preprocessing (Step 4.3)
def preprocess_text(text):

    # Convert text to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove usernames
    text = re.sub(r"@\w+", "", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

# Apply preprocessing to the training posts
train_data["cleaned_text"] = train_data["text"].apply(preprocess_text)

# Apply preprocessing to the demonstration posts
demo_data["cleaned_text"] = demo_data["text"].apply(preprocess_text)

st.subheader("Text Preprocessing Results")

st.dataframe(
    train_data[["id", "text", "cleaned_text"]]
)

# Apply preprocessing to the demonstration posts
demo_data["cleaned_text"] = demo_data["text"].apply(preprocess_text)

# 4.4 Feature Extraction

# Get cleaned training text
X_train = train_data["cleaned_text"]

# Get training labels
y_train = train_data["label"]

# Create word count vocabulary
vectorizer = CountVectorizer()

# Convert training text into word counts
X_train_counts = vectorizer.fit_transform(X_train)

# Display vocabulary
st.subheader("Feature Extraction Results")

st.write("Total vocabulary words:", len(vectorizer.vocabulary_))

st.write("Word count matrix:")
st.write(X_train_counts.toarray())

st.write("Vocabulary:")
st.write(vectorizer.get_feature_names_out())

# 4.5 Train Multinomial Naive Bayes

# Create the classifier
model = MultinomialNB()

# Train the model
model.fit(X_train_counts, y_train)

st.subheader("Model Training")

st.success("Multinomial Naive Bayes model trained successfully!")

st.write("Training posts used:", len(X_train))
st.write("Classes learned:", model.classes_)

# 4.6 Classification Function

def classify_post(post):

    # Preprocess the new post
    cleaned_text = preprocess_text(post)

    # Convert text using the training vocabulary
    word_counts = vectorizer.transform([cleaned_text])

    # Predict the class
    prediction = model.predict(word_counts)[0]

    # Calculate class probabilities
    probabilities = model.predict_proba(word_counts)[0]

    # Get probability of predicted class
    class_index = list(model.classes_).index(prediction)

    confidence = probabilities[class_index] * 100

    return prediction, confidence

# 5. User Interface

st.divider()

st.header("Classify an X Post")

input_method = st.radio(
    "Choose your input method:",
    ["Select an existing post", "Enter a new post"]
)

post_text = ""

if input_method == "Select an existing post":

    selected_id = st.selectbox(
        "Select a demonstration post:",
        demo_data["id"].tolist()
    )

    post_text = demo_data.loc[
        demo_data["id"] == selected_id, "text"
    ].iloc[0]

    st.text_area(
        "Selected post:",
        value=post_text,
        height=150,
        disabled=True
    )

else:

    post_text = st.text_area(
        "Enter your X post here:",
        placeholder="Paste your X post here...",
        height=150
    )

if st.button("Classify Post"):

    if post_text.strip() == "":
        st.warning("Please enter or select a post.")

    else:

        prediction, confidence = classify_post(post_text)

        st.subheader("Classification Result")

        if prediction == "Relevant":
            st.success("Prediction: Relevant")
        else:
            st.error("Prediction: Irrelevant")

        st.metric(
            "Prediction Probability",
            f"{confidence:.2f}%"
        )
