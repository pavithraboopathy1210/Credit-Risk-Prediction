from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and scaler
rf_model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    revolving = float(request.form["revolving"])
    age = int(request.form["age"])
    late30 = int(request.form["late30"])
    debt = float(request.form["debt"])
    income = float(request.form["income"])
    opencredit = int(request.form["opencredit"])
    late90 = int(request.form["late90"])
    realestate = int(request.form["realestate"])
    late60 = int(request.form["late60"])
    dependents = int(request.form["dependents"])

    data = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines":[revolving],
        "age":[age],
        "NumberOfTime30-59DaysPastDueNotWorse":[late30],
        "DebtRatio":[debt],
        "MonthlyIncome":[income],
        "NumberOfOpenCreditLinesAndLoans":[opencredit],
        "NumberOfTimes90DaysLate":[late90],
        "NumberRealEstateLoansOrLines":[realestate],
        "NumberOfTime60-89DaysPastDueNotWorse":[late60],
        "NumberOfDependents":[dependents]
    })

    data = scaler.transform(data)

    prediction = rf_model.predict(data)[0]
    probability = rf_model.predict_proba(data)[0][1]

    if prediction == 1:
        result = "High Risk Customer"
    else:
        result = "Low Risk Customer"

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability*100,2)
    )

if __name__ == "__main__":
    app.run(debug=True)