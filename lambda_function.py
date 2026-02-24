import json
import boto3
import os
import numpy as np
import joblib
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

# --- CONFIGURATION ---
BUCKET_NAME = 'energy-project-backend'  # Update with your actual Bucket B name
MODEL_FILE = 'energy_model.h5'
SCALER_FILE = 'scaler.gz'
LOCAL_MODEL_PATH = '/tmp/' + MODEL_FILE
LOCAL_SCALER_PATH = '/tmp/' + SCALER_FILE

# Global variables to cache the model (Speed up subsequent runs)
model = None
scaler = None
s3 = boto3.client('s3')

def load_resources():
    """
    Downloads model/scaler from S3 to Lambda's temp storage if not already there.
    """
    global model, scaler
    
    # 1. Load Model
    if model is None:
        if not os.path.exists(LOCAL_MODEL_PATH):
            print(f"Downloading {MODEL_FILE} from S3...")
            s3.download_file(BUCKET_NAME, MODEL_FILE, LOCAL_MODEL_PATH)
        print("Loading Keras model...")
        model = tf.keras.models.load_model(LOCAL_MODEL_PATH)

    # 2. Load Scaler
    if scaler is None:
        if not os.path.exists(LOCAL_SCALER_PATH):
            print(f"Downloading {SCALER_FILE} from S3...")
            s3.download_file(BUCKET_NAME, SCALER_FILE, LOCAL_SCALER_PATH)
        print("Loading Scaler...")
        scaler = joblib.load(LOCAL_SCALER_PATH)

def lambda_handler(event, context):
    """
    The main function AWS triggers.
    """
    global model, scaler
    
    try:
        # 1. Parse Input (Handle both direct JSON and API Gateway stringified body)
        print("Received Event:", event)
        if 'body' in event:
            body = json.loads(event['body'])
        else:
            body = event

        voltage = float(body.get('voltage', 0))
        current = float(body.get('current', 0))

        # 2. Calculate Active Power (kW)
        # Formula: Power (kW) = (Voltage * Current) / 1000
        # We assume Power Factor = 1 for this simulation
        actual_power_kw = (voltage * current) / 1000.0
        print(f"Calculated Power: {actual_power_kw} kW")

        # 3. Load Resources (Model & Scaler)
        load_resources()

        # 4. Preprocess Data for AI
        # The model expects input shape: (1, 24, 1) -> (1 Sample, 24 Hours, 1 Feature)
        # TRICK: We repeat the current power 24 times to simulate a "steady state" history
        
        # Scale the power value (0 to 1)
        # Note: scaler expects a 2D array [[value]]
        scaled_power = scaler.transform([[actual_power_kw]])[0][0]
        
        # Create sequence: [scaled_power, scaled_power, ... 24 times]
        input_sequence = np.array([scaled_power] * 24)
        
        # Reshape for LSTM: (1, 24, 1)
        input_data = input_sequence.reshape(1, 24, 1)

        # 5. Run Prediction
        predicted_scaled = model.predict(input_data)
        
        # Inverse transform to get real kW back
        predicted_kw = scaler.inverse_transform(predicted_scaled)[0][0]
        print(f"AI Predicted Power: {predicted_kw} kW")

        # 6. Determine Status (Logic)
        # If Actual usage is significantly higher than Predicted, it's WASTE.
        # Threshold: If Actual is > 20% higher than Predicted
        threshold = predicted_kw * 1.2
        
        status = "Normal"
        if actual_power_kw > threshold:
            status = "Wastage Detected"
        elif actual_power_kw < 0.1:
             status = "Idle" # Very low power

        # 7. Return JSON Response
        return {
            'statusCode': 200,
            'headers': {
                'Access-Control-Allow-Origin': '*',  # CORS Header for Frontend
                'Access-Control-Allow-Headers': 'Content-Type'
            },
            'body': json.dumps({
                "prediction": status,
                "value": round(predicted_kw * 1000, 2), # Convert back to Watts for display
                "actual_watts": round(actual_power_kw * 1000, 2),
                "message": f"Based on history, expected {round(predicted_kw*1000)}W"
            })
        }

    except Exception as e:
        print("Error:", str(e))
        return {
            'statusCode': 500,
            'body': json.dumps({"error": str(e)})
        }