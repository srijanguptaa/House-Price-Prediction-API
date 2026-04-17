from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("../model/model.pkl")
columns = joblib.load("../model/columns.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if data is None:
            return jsonify({"error": "Invalid JSON"}), 400

        input_df = pd.DataFrame([data])

        binary_cols = ['mainroad', 'guestroom', 'basement',
                       'hotwaterheating', 'airconditioning', 'prefarea']

        for col in binary_cols:
            input_df[col] = input_df[col].astype(str).str.lower().map({'yes': 1, 'no': 0})

        input_df = pd.get_dummies(input_df, columns=['furnishingstatus'], drop_first=True)

        input_df = input_df.reindex(columns=columns, fill_value=0)

        if input_df.isnull().values.any():
            return jsonify({"error": "Invalid input"}), 400

        prediction = model.predict(input_df)

        return jsonify({"predicted_price": float(prediction[0])})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)