
from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and encoder
model = joblib.load('model/crop_recommendation_model.pkl')
label_encoder = joblib.load('model/label_encoder.pkl')

@app.route('/')
def home():
    return render_template('index.html', prediction_text='')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Make prediction
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = model.predict(features)
        crop = label_encoder.inverse_transform(prediction)[0]

        return render_template('index.html', prediction_text=f"🌾 Recommended Crop: {crop.title()}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"❌ Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
