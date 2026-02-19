from flask import Flask, request
import numpy as np
import joblib
import os

# Load trained model
model = joblib.load("model.pkl")

app = Flask(__name__)

flower_names = ["Setosa 🌿", "Versicolor 🌸", "Virginica 🌺"]

@app.route("/")
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Iris Flower Classification</title>
        <style>
            body {
                margin: 0;
                font-family: 'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #11998e, #38ef7d);
                display: flex;
                justify-content: center;
                align-items: center;
                height: 100vh;
                color: white;
            }

            .container {
                background: rgba(255, 255, 255, 0.15);
                backdrop-filter: blur(15px);
                padding: 40px;
                border-radius: 20px;
                width: 450px;
                text-align: center;
                box-shadow: 0 8px 32px rgba(0,0,0,0.3);
            }

            h1 {
                margin-bottom: 10px;
            }

            .subtitle {
                font-size: 14px;
                margin-bottom: 25px;
                opacity: 0.9;
            }

            input {
                width: 100%;
                padding: 10px;
                margin-bottom: 12px;
                border-radius: 10px;
                border: none;
                outline: none;
            }

            button {
                margin-top: 15px;
                padding: 12px;
                border-radius: 10px;
                border: none;
                background: white;
                color: #11998e;
                font-weight: bold;
                cursor: pointer;
                transition: 0.3s;
            }

            button:hover {
                background: #38ef7d;
                transform: scale(1.05);
            }

            .result {
                margin-top: 20px;
                padding: 15px;
                border-radius: 15px;
                font-size: 18px;
                font-weight: bold;
                background: rgba(255,255,255,0.3);
            }

            a {
                display: inline-block;
                margin-top: 20px;
                text-decoration: none;
                color: white;
                font-weight: bold;
            }
        </style>
    </head>
    <body>

    <div class="container">
        <h1>🌸 Iris Flower Classifier</h1>
        <p class="subtitle">SVM Based ML Model</p>

        <form action="/predict" method="post">
            <input type="number" step="0.1" name="sl" placeholder="Sepal Length (cm)" required>
            <input type="number" step="0.1" name="sw" placeholder="Sepal Width (cm)" required>
            <input type="number" step="0.1" name="pl" placeholder="Petal Length (cm)" required>
            <input type="number" step="0.1" name="pw" placeholder="Petal Width (cm)" required>

            <button type="submit">Predict Flower</button>
        </form>
    </div>

    </body>
    </html>
    """


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["sl"]),
            float(request.form["sw"]),
            float(request.form["pl"]),
            float(request.form["pw"])
        ]

        input_data = np.array([features])
        prediction = model.predict(input_data)[0]

        result = flower_names[prediction]

        return f"""
        <html>
        <head>
            <title>Prediction Result</title>
            <style>
                body {{
                    margin: 0;
                    font-family: 'Segoe UI', sans-serif;
                    background: linear-gradient(135deg, #11998e, #38ef7d);
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    height: 100vh;
                    color: white;
                }}

                .container {{
                    background: rgba(255, 255, 255, 0.15);
                    backdrop-filter: blur(15px);
                    padding: 40px;
                    border-radius: 20px;
                    width: 400px;
                    text-align: center;
                }}

                .result {{
                    padding: 20px;
                    border-radius: 15px;
                    font-size: 22px;
                    font-weight: bold;
                    background: rgba(255,255,255,0.3);
                }}

                a {{
                    display: inline-block;
                    margin-top: 20px;
                    text-decoration: none;
                    color: white;
                    font-weight: bold;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Prediction Result</h1>
                <div class="result">
                    {result}
                </div>
                <a href="/">Classify Another Flower</a>
            </div>
        </body>
        </html>
        """

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10001))
    app.run(host="0.0.0.0", port=port)
