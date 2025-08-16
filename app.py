# app.py
# Import necessary libraries
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

# Initialize the Flask application
app = Flask(__name__)
# Enable Cross-Origin Resource Sharing (CORS) to allow frontend communication
CORS(app)

# --- MODEL LOADING ---
# Load the pre-trained XGBoost model from the file
# Ensure 'laptop_price_xgb.pkl' is in the same directory as this script
try:
    model = joblib.load("laptop_price_xgb.pkl")
    # Extract the feature names that the model was trained on
    model_features = model.get_booster().feature_names
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: 'laptop_price_xgb.pkl' not found. Make sure the model file is in the correct directory.")
    model = None
    model_features = []

# --- API ENDPOINT FOR PREDICTION ---
# Define the '/predict' route, which will handle POST requests
@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives laptop specifications in a JSON object,
    prepares the data for the model, makes a prediction,
    and returns the predicted price.
    """
    if not model:
        # Return an error if the model failed to load
        return jsonify({'error': 'Model not loaded. Check server logs.'}), 500

    try:
        # Get the JSON data sent from the frontend
        data = request.get_json()
        
        # --- DATA PREPARATION ---
        # Create a pandas DataFrame from the received data.
        # It's crucial that the DataFrame has columns in the exact same order
        # as the features the model was trained on.
        # The 'model_features' list ensures this correct ordering.
        input_df = pd.DataFrame([data], columns=model_features)
        
        # Ensure all columns are numeric, coercing errors to NaN (which XGBoost can handle if configured)
        for col in input_df.columns:
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
        
        # Fill any potential missing values with 0 (a safe default)
        input_df.fillna(0, inplace=True)

        # --- PREDICTION ---
        # Use the model to predict the price. The result is a numpy array.
        prediction_array = model.predict(input_df)
        
        # Extract the first (and only) value from the prediction array
        predicted_price = prediction_array[0]
        
        # Ensure the price is a standard Python float for JSON serialization
        price_to_return = float(predicted_price)

        # --- RESPONSE ---
        # Return the prediction in a JSON format
        return jsonify({'predicted_price': price_to_return})

    except Exception as e:
        # If any error occurs during the process, log it and return an error message
        print(f"An error occurred: {e}")
        return jsonify({'error': 'An error occurred during prediction.'}), 400

# --- RUN THE APPLICATION ---
# This block ensures the server runs only when the script is executed directly
if __name__ == '__main__':
    # Run the Flask app on localhost at port 5000
    # debug=True allows for automatic reloading when you save changes
    app.run(debug=True, port=5000)
