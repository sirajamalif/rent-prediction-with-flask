import pickle
import numpy as np
from flask import Flask, request, render_template, jsonify

app = Flask(__name__, template_folder="templates")

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        size = float(request.form.get("size"))
    except (TypeError, ValueError):
        return jsonify(error="Invalid input for size."), 400

    data = np.array([[size]])
    pred = model.predict(data)
    rent_pred = float(pred[0])
    return jsonify(result=f"Predicted Rent: {rent_pred:,.2f}")

if __name__ == "__main__":
    app.run(debug=True)
