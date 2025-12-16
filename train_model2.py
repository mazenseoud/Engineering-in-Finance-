import pandas as pd
import numpy as np
from sklearn.preprocessing import QuantileTransformer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# --- 1. Configuration & Hyperparameters ---
FILE_PATH = 'data.xlsx' 
SEQUENCE_LENGTH = 20 # (longer sequence)
TEST_SET_PERCENTAGE = 0.15
VALIDATION_SET_PERCENTAGE = 0.15
BATCH_SIZE = 16 #   from 32 to 16
EPOCHS = 100

# --- 2. Data Loading & Preprocessing ---

def load_and_preprocess_data(filepath):
    """
    Loads, cleans, and preprocesses the semiconductor data.
    """
    print(f"Loading data from {filepath}...")
    
    try:
        df = pd.read_excel(filepath)
    except FileNotFoundError:
        print(f"Error: Data file not found at {filepath}")
        return None, None, None, None
    except Exception as e:
        print(f"An error occurred loading the Excel file: {e}")
        return None, None, None, None

    # Define our *INPUT* features and *OUTPUT* targets
    target_features = ['Original_X', 'Original_Y']
    
    # --- FIX 1: Drop NaNs ---
    print(f"Original data shape: {df.shape}")
    df.dropna(subset=target_features, inplace=True)
    print(f"Shape after dropping NaNs: {df.shape}")
    

    
    df.reset_index(drop=True, inplace=True) # Reset index after dropping rows

    # --- Feature Engineering ---
    df['ROUTE_ID_short'] = df['ROUTE_ID'].astype(str).str[:4]
    categorical_features = ['Layer', 'Cur_Tool', 'Pre_Tool2', 'EGA_MARK', 'CUSTOMER', 'ROUTE_ID_short', 'Longrun']

    # --- Correct Feature Creation ---

    # 1. Create Features DataFrame
    print("Performing one-hot encoding...")
    valid_cat_features = []
    for col in categorical_features:
        if col in df.columns:
            valid_cat_features.append(col)
        else:
            print(f"Warning: Categorical column '{col}' not found. It will be skipped.")
            
    features_df = pd.get_dummies(df[valid_cat_features], columns=valid_cat_features, dummy_na=True)
    feature_columns = features_df.columns.tolist()

    # 2. Create Targets DataFrame
    print("Scaling target variables...")
    target_scaler = QuantileTransformer(output_distribution='normal', random_state=42)

    if not all(col in df for col in target_features): 
        print(f"Error: Target columns '{target_features}' not found in the data.")
        return None, None, None, None
    
    if df.empty:
        print("Error: No data remaining. Check source data.")
        return None, None, None, None
        
    targets_df_scaled = target_scaler.fit_transform(df[target_features])
    targets_df = pd.DataFrame(targets_df_scaled, columns=target_features)
    
    # --- END OF FIX ---

    print(f"Data preprocessed. Found {len(feature_columns)} total input features after encoding.")
    
    return features_df, targets_df, target_scaler, feature_columns

# --- 3. Sequence Creation ---

def create_sequences(features_data, target_data, sequence_length):
    X, y = [], []
    for i in range(len(features_data) - sequence_length):
        end_ix = i + sequence_length
        X.append(features_data[i:end_ix])
        y.append(target_data[end_ix])
        
    return np.array(X), np.array(y)

# --- 4. Model Building ---

def build_model(input_shape, num_outputs=2):
    print("Building LSTM model...")
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(LSTM(units=150, return_sequences=True)) 
    model.add(Dropout(0.2))
    model.add(LSTM(units=150, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=75, activation='relu'))
    model.add(Dense(units=num_outputs)) 
    model.compile(optimizer='adam', loss='mean_absolute_error') 
    return model

# --- 5. Main Execution ---

def main():
    # Step 1: Load and preprocess data
    features_df, targets_df, target_scaler, feature_columns = load_and_preprocess_data(FILE_PATH)
    
    if features_df is None:
        print("Data loading failed. Exiting.")
        return 

    features_np = features_df.values
    targets_np = targets_df.values
    
    # Step 2: Split data chronologically
    print("Splitting data into train, validation, and test sets...")
    
    num_samples = len(features_np)
    if num_samples < 50: 
        print(f"Error: Dataset is too small ({num_samples} rows). Not enough data to train/validate/test.")
        return

    test_split_index = int(num_samples * (1 - TEST_SET_PERCENTAGE))
    val_split_index = int(test_split_index * (1 - VALIDATION_SET_PERCENTAGE))
    
    X_train_val_raw = features_np[:test_split_index]
    X_test_raw = features_np[test_split_index:]
    X_train_raw = X_train_val_raw[:val_split_index]
    X_val_raw = X_train_val_raw[val_split_index:]

    y_train_val_raw = targets_np[:test_split_index]
    y_test_raw = targets_np[test_split_index:]
    y_train_raw = y_train_val_raw[:val_split_index]
    y_val_raw = y_train_val_raw[val_split_index:]

    # Step 3: Create sequences
    print("Creating time series sequences...")
    X_train, y_train = create_sequences(X_train_raw, y_train_raw, SEQUENCE_LENGTH)
    X_val, y_val = create_sequences(X_val_raw, y_val_raw, SEQUENCE_LENGTH)
    X_test, y_test = create_sequences(X_test_raw, y_test_raw, SEQUENCE_LENGTH)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape:   {X_val.shape}")
    print(f"X_test shape:  {X_test.shape}")

    if X_train.shape[0] == 0 or X_val.shape[0] == 0:
        print("\nError: No training or validation sequences were created. Check data size and split percentages.")
        return

    # Step 4: Build the model
    model_input_shape = (X_train.shape[1], X_train.shape[2]) 
    model = build_model(model_input_shape, num_outputs=y_train.shape[1])
    model.summary() 
    
    # Step 5: Train the model
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    print("\n--- Starting Model Training ---")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE, # This variable is now 16
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    print("--- Model Training Complete ---")

    # Step 6: Evaluate the model
    print("\n--- Evaluating Model on Test Set ---")
    
    if X_test.shape[0] == 0:
        print("No test sequences were created. Skipping final evaluation.")
    else:
        test_loss = model.evaluate(X_test, y_test, verbose=0)
        print(f"Test Loss (MAE): {test_loss}") # Note: This is now MAE, not MSE
        
        # Step 7: Make predictions and inverse-scale them
        print("Making predictions on test set...")
        y_pred_scaled = model.predict(X_test)
        
        y_pred = target_scaler.inverse_transform(y_pred_scaled)
        y_test_actual = target_scaler.inverse_transform(y_test)
        
        # --- 7. Show Example Predictions ---
        print("\n--- Example Predictions (Actual vs. Predicted) ---")
        
        results_df = pd.DataFrame({
            'Actual_Original_X': y_test_actual[:, 0],
            'Predicted_Original_X': y_pred[:, 0],
            'Actual_Original_Y': y_test_actual[:, 1],
            'Predicted_Original_Y': y_pred[:, 1],
        })
        
        # Calculate error
        results_df['Error_X'] = results_df['Actual_Original_X'] - results_df['Predicted_Original_X']
        results_df['Error_Y'] = results_df['Actual_Original_Y'] - results_df['Predicted_Original_Y']
        
        print(results_df.head(10))
        
        # Print average error
        print("\n--- Average Prediction Error ---")
        print(f"Average Absolute Error for X: {np.mean(np.abs(results_df['Error_X'])):.6f}")
        print(f"Average Absolute Error for Y: {np.mean(np.abs(results_df['Error_Y'])):.6f}")

        # --- Calculate % Accuracy based on +-0.02 error tolerance ---
        print("\n--- Custom Accuracy Score (Outlier Model) ---")
        
        # Define the acceptable error
        error_tolerance = 0.02
        
        # Find all predictions that are "Accurate"
        accurate_x_preds = np.abs(results_df['Error_X']) <= error_tolerance
        accurate_y_preds = np.abs(results_df['Error_Y']) <= error_tolerance
        
        # Calculate the % accuracy
        accuracy_x = np.mean(accurate_x_preds) * 100
        accuracy_y = np.mean(accurate_y_preds) * 100
        
        print(f"Accuracy for X (error <= {error_tolerance}): {accuracy_x:.2f}%")
        print(f"Accuracy for Y (error <= {error_tolerance}): {accuracy_y:.2f}%")
        print(f"Overall Accuracy (both X and Y are correct): {np.mean(accurate_x_preds & accurate_y_preds) * 100:.2f}%")
        # --- END OF FIX ---

    # Plot training history
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Training History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MAE)')
    plt.legend()
    plt.savefig('training_loss_plot.png')
    print("\nSaved training loss plot to 'training_loss_plot.png'")


# Run the main function when the script is executed
if __name__ == "__main__":
    main()