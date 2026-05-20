from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

app = Flask(__name__)

# Create model folder
if not os.path.exists("model"):
    os.makedirs("model")

# Load dataset
data = pd.read_csv("Smart_Traffic_IoT.csv")

print("Dataset Columns:")
print(data.columns)

# Label Encoding
le_time = LabelEncoder()
le_weather = LabelEncoder()

# Encode dataset columns
data['time_of_day'] = le_time.fit_transform(data['time_of_day'])
data['weather_condition'] = le_weather.fit_transform(data['weather_condition'])

# Features and Target
X = data[['vehicle_count', 'time_of_day', 'weather_condition']]
y = data['is_congested']

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, "model/traffic_model.pkl")

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    vehicle_count = int(request.form['vehicles'])
    time = request.form['time']
    weather = request.form['weather']

    # Encode user input
    time_encoded = le_time.transform([time])[0]
    weather_encoded = le_weather.transform([weather])[0]

    # Prediction
    prediction = model.predict([
        [vehicle_count, time_encoded, weather_encoded]
    ])

    # Result
    if prediction[0] == 1:
        result = "⚠ Traffic Congestion Predicted"
    else:
        result = "✅ Traffic Flow Normal"

    return render_template(
        'index.html',
        prediction_text=result
    )

# Run app
if __name__ == '__main__':
    app.run(debug=True)