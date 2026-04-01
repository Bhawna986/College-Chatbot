import json
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
import mysql.connector

# -----------------------------
# 1️⃣ Chatbot model (NLP)
# -----------------------------
with open('intents.json') as file:
    data = json.load(file)

texts, labels = [], []
for intent in data['intents']:
    for pattern in intent['patterns']:
        texts.append(pattern)
        labels.append(intent['tag'])

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

chat_model = LogisticRegression()
chat_model.fit(X, labels)

pickle.dump(chat_model, open('chat_model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
print("Chatbot model trained and saved!")

# -----------------------------
# 2️⃣ Load student data
# -----------------------------
db = mysql.connector.connect(
    host="127.0.0.1",
    user="root",
    password="Bhawnavashisth123",
    database="college",
)
students_df = pd.read_sql("SELECT * FROM students", con=db)
print("Student data loaded:\n", students_df)

# -----------------------------
# 3️⃣ Marks prediction (Regression)
# -----------------------------
marks_features = students_df[["midterm1", "midterm2", "attendance"]]
marks_target = students_df["marks"]

marks_model = LinearRegression()
marks_model.fit(marks_features, marks_target)

pickle.dump(marks_model, open("marks_model.pkl", "wb"))
print("Marks prediction model trained!")

# -----------------------------
# 4️⃣ Backlog prediction (Classification)
# -----------------------------
students_df['has_backlog'] = (students_df['backlogs'] > 0).astype(int)
backlog_features = students_df[["marks", "backlogs", "midterm1", "midterm2", "attendance"]]

scaler = StandardScaler()
backlog_features_scaled = scaler.fit_transform(backlog_features)

backlog_model = LogisticRegression()
backlog_model.fit(backlog_features_scaled, students_df['has_backlog'])

pickle.dump(backlog_model, open("backlog_model.pkl", "wb"))
pickle.dump(scaler, open("backlog_scaler.pkl", "wb"))
print("Backlog prediction model trained!")