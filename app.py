import mysql.connector
import pymysql
from flask import Flask, render_template, request, jsonify
import json
import random
import pickle
import numpy as np

app = Flask(__name__)
import pickle

marks_model = pickle.load(open("marks_model.pkl", "rb"))
backlog_model = pickle.load(open("backlog_model.pkl", "rb"))


# =============================
# MySQL connection
# =============================
db = pymysql.connect(
    host="127.0.0.1",
    user="root",
    password="Bhawnavashisth123",
    database="college",
)
cursor = db.cursor()
print("Connected to MySQL successfully!")

with open("marks_model.pkl", "rb") as f:
    marks_model = pickle.load(f)
with open("backlog_model.pkl", "rb") as f:
    backlog_model = pickle.load(f)
with open("backlog_scaler.pkl", "rb") as f:
    backlog_scaler = pickle.load(f)

# Load intents
with open("intents.json") as file:
    intents = json.load(file)

# DB functions

def get_fee(branch):
    cursor.execute("SELECT fee FROM fees WHERE branch=%s", (branch,))
    result = cursor.fetchone()
    if result:
        return f"Fee for {branch} is {result[0]}"
    return "Branch not found"

def get_topper():
    cursor.execute("SELECT name, marks FROM students ORDER BY marks DESC LIMIT 1")
    result = cursor.fetchone()
    if result:
        return f"Topper is {result[0]} with {result[1]} marks"
    return "No data found"
def get_most_backlogs():
    cursor.execute("select name, backlogs from students order by backlogs DESC LIMIT 1")
    result=cursor.fetchone()
    if result:
        return f"{result[0]} has most backlogs which is {result[1]}"
    else:
        "no data found"

def get_backlogs():
    cursor.execute("SELECT COUNT(*) FROM students WHERE backlogs > 0")
    result = cursor.fetchone()
    return f"{result[0]} student{'s' if result[0] != 1 else ''} have backlogs"

def student_backlog(name):
    cursor.execute("SELECT backlogs, midterm1, midterm2, attendance FROM students WHERE name = %s", (name,))
    result = cursor.fetchone()
    if result is None:
        return f"No record found for {name}"
    backlogs, mid1, mid2, attendance = result
    if backlogs == 0:
        return f"{name} has no backlogs"
    elif backlogs == 1:
        return f"{name} has 1 backlog"
    else:
        return f"{name} has {backlogs} backlogs"

def get_attendance(name):
    cursor.execute("select attendance from students where name =%s",(name,))
    result=cursor.fetchone()
    return f"{name}'s attendance is {result[0]}%"

# =============================
# ML prediction functions
# =============================
def predict_marks(name):
    cursor.execute("SELECT midterm1, midterm2 FROM students WHERE name=%s", (name,))
    result = cursor.fetchone()
    if result:
        mid1, mid2 = result
        predicted = marks_model.predict([[mid1, mid2]])[0]
        return f"Predicted marks for {name} in next exam: {predicted:.2f}"
    return f"No record found for {name}"

def predict_backlog_clear(name):
    cursor.execute("SELECT midterm1, midterm2, attendance, backlogs FROM students WHERE name=%s", (name,))
    result = cursor.fetchone()
    if result:
        mid1, mid2, attendance, backlogs = result
        X = backlog_scaler.transform([[mid1, mid2, attendance, backlogs]])
        prob = backlog_model.predict_proba(X)[0][1]
        return f"Probability that {name} will clear backlog: {prob*100:.2f}%"
    return f"No record found for {name}"

def class_backlog_percentage():
    cursor.execute("SELECT COUNT(*) FROM students")
    total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM students WHERE backlogs>0")
    with_backlog = cursor.fetchone()[0]
    return f"Class backlog percentage: {with_backlog/total*100:.2f}%"

# =============================
# Chatbot logic
# =============================
def get_response(user_input):
    user_input_lower = user_input.lower()

    # DB queries
    if "fee" in user_input_lower:
        if "cse" in user_input_lower:
            return get_fee("CSE")
        elif "it" in user_input_lower:
            return get_fee("IT")
        else:
            return "Please specify branch (CSE/IT)."
    if "attendance of" in user_input_lower:
        name = user_input_lower.replace("attendance of", "").strip().title()
        return get_attendance(name)
    if "backlog of" in user_input_lower:
        name = user_input_lower.replace("backlog of", "").strip().title()
        return student_backlog(name)

    if "topper" in user_input_lower:
        return get_topper()
    if "most backlogs" in user_input:
        return get_most_backlogs()

    if "backlogs" in user_input_lower or "how many students" in user_input_lower:
        return get_backlogs()

    # ML predictions
    if "predict marks for" in user_input_lower:
        name = user_input_lower.replace("predict marks for", "").strip().title()
        return predict_marks(name)

    if "backlog chance for" in user_input_lower:
    # Extract name safely
        name = user_input_lower.replace("backlog chance for", "").strip().title()
    
    # Fetch student data
        cursor.execute(
        "SELECT marks, backlogs, midterm1, midterm2, attendance FROM students WHERE name=%s",
        (name,)
    )
        result = cursor.fetchone()
    
        if not result:
            return f"No record found for {name}"

        marks, backlogs, midterm1, midterm2, attendance = result

        # Only predict if student has at least 1 backlog
        if backlogs <= 0:
            return f"{name} has no backlog, so no prediction needed."

        # Prepare features for prediction
        features = [[marks, backlogs, midterm1, midterm2, attendance]]

        # Scale features if scaler is available
        if 'backlog_scaler' in globals() and backlog_scaler is not None:
            features = backlog_scaler.transform(features)

        # Predict probability of clearing backlog
        predicted_clear_prob = backlog_model.predict_proba(features)[0][1]  # probability of clearing
        predicted_fail_prob = 1 - predicted_clear_prob

        return f"{name}'s chance to clear backlog: {predicted_clear_prob*100:.2f}% | Chance to fail: {predicted_fail_prob*100:.2f}%"

    if "class backlog" in user_input_lower:
        return class_backlog_percentage()

    # 2️⃣ intents (basic chat)
    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            if pattern.lower() in user_input_lower:
                return random.choice(intent["responses"])

    # 3️⃣ fallback
    return "Sorry, I didn't understand"

# =============================
# Routes
# =============================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_response():
    user_input = request.form["msg"]
    response = get_response(user_input)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)