from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("healthcare_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None

    if request.method == "POST":
        values = [
            float(request.form["age"]),
            float(request.form["bmi"]),
            float(request.form["glucose"]),
            float(request.form["bp"]),
            float(request.form["insulin"]),
            float(request.form["cholesterol"]),
            float(request.form["history"])
        ]

        scaled = scaler.transform([values])
        prob = model.predict_proba(scaled)[0][1]
        probability = round(prob, 2)

        if prob < 0.4:
            result = "LOW RISK"
        elif prob < 0.7:
            result = "MEDIUM RISK"
        else:
            result = "HIGH RISK"

    return render_template("index.html", result=result, probability=probability)

app.run(debug=True)
