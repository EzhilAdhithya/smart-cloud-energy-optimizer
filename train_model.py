import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- CONFIGURATION ---
DATA_FILE = 'household_power_consumption.txt'
MODEL_NAME = 'energy_model.h5'
SCALER_NAME = 'scaler.gz'
TIME_STEP = 24  # Use past 24 hours to predict next hour

def train_energy_model():
    # 1. LOAD DATA
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please download the dataset first.")
        return

    print("Step 1/5: Loading dataset... (This may take a moment)")
    # The dataset uses ';' as separators and '?' for missing values
    df = pd.read_csv(DATA_FILE, sep=';', 
                     low_memory=False, 
                     na_values=['nan', '?'])
    # Combine Date and Time manually as parse_dates dict is deprecated
    df['dt'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)
    df.set_index('dt', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)

    # 2. CLEAN & RESAMPLE
    print("Step 2/5: Cleaning and resampling data...")
    # Drop rows with missing values
    df.dropna(inplace=True)

    # Convert columns to numeric
    cols = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity']
    for c in cols:
        df[c] = pd.to_numeric(df[c])

    # Resample to Hourly data (The raw data is minutely, which is too big for quick training)
    # 'H' stands for Hour. We take the mean value for that hour.
    df_hourly = df.resample('h').mean()
    df_hourly.dropna(inplace=True)
    
    # We focus on 'Global_active_power' as our target
    data_values = df_hourly[['Global_active_power']].values
    
    # 3. PREPROCESS (SCALING)
    print("Step 3/5: Scaling data and creating sequences...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data_values)

    # Save the scaler so the Frontend/Lambda can interpret the results later
    joblib.dump(scaler, SCALER_NAME)
    print(f"   > Scaler saved as '{SCALER_NAME}'")

    # Create sequences: X = past 24 hours, Y = next hour
    X, y = [], []
    for i in range(len(scaled_data) - TIME_STEP - 1):
        a = scaled_data[i:(i + TIME_STEP), 0]
        X.append(a)
        y.append(scaled_data[i + TIME_STEP, 0])
    
    X = np.array(X)
    y = np.array(y)

    # Reshape input to be [samples, time steps, features] (Required for LSTM)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # 4. BUILD MODEL
    print("Step 4/5: Building LSTM model...")
    model = Sequential()
    # Layer 1: LSTM
    model.add(LSTM(50, return_sequences=True, input_shape=(TIME_STEP, 1)))
    # Layer 2: LSTM
    model.add(LSTM(50, return_sequences=False))
    # Layer 3: Dense (Output)
    model.add(Dense(25))
    model.add(Dense(1)) # Predicts the single power value

    model.compile(optimizer='adam', loss='mean_squared_error')

    # 5. TRAIN & SAVE
    print("Step 5/5: Training model... (This will take time based on your CPU/GPU)")
    # 'epochs=5' is low for speed. Increase to 20 for better accuracy.
    model.fit(X, y, batch_size=64, epochs=5, verbose=1)

    model.save(MODEL_NAME)
    print(f"\nSUCCESS! Model saved as '{MODEL_NAME}'")
    print("You can now upload 'energy_model.h5' and 'scaler.gz' to your S3 bucket.")

if __name__ == "__main__":
    train_energy_model()