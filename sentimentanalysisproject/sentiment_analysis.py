import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

from textblob import TextBlob

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Dataset
data = {
    'review': [
        'This product is amazing',
        'I hate this item',
        'Very good quality',
        'Worst experience ever',
        'Absolutely fantastic service',
        'Not worth the money',
        'I really enjoyed this',
        'Terrible product',
        'Excellent performance',
        'Very disappointing'
    ],

    'sentiment': [
        'Positive',
        'Negative',
        'Positive',
        'Negative',
        'Positive',
        'Negative',
        'Positive',
        'Negative',
        'Positive',
        'Negative'
    ]
}

df = pd.DataFrame(data)

# Initialize tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return ' '.join(words)

# Clean reviews
df['cleaned_review'] = df['review'].apply(clean_text)

# Convert text to vectors
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df['cleaned_review'])

y = df['sentiment']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Report
print(classification_report(y_test, y_pred))

# Custom review
new_review = "This phone is really awesome"

cleaned = clean_text(new_review)

vector = vectorizer.transform([cleaned])

prediction = model.predict(vector)

print("Custom Review Prediction:")
print(prediction[0])

# TextBlob sentiment
blob = TextBlob(new_review)

print("Polarity:", blob.sentiment.polarity)