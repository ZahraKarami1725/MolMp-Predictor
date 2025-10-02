# mol_predictor.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Cheminformatics Libraries
from rdkit import Chem
from rdkit.Chem import Descriptors

# ML Libraries
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# --- Configuration ---
DATA_PATH = 'data/melting_point_data.csv'
TARGET_PROPERTY = 'MP' # The column name for Melting Point
SMILES_COL = 'SMILES'
# --------------------

# === RDKit Feature Generation Function ===
def generate_rdkit_descriptors(smiles_list):
    """
    Generates RDKit's standard set of molecular descriptors (features).
    """
    descriptor_names = [d[0] for d in Descriptors.descList]
    descriptor_list = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            descriptor_list.append([None] * len(descriptor_names))
            continue
        
        # Calculate descriptors
        descriptors = [d[1](mol) for d in Descriptors.descList]
        descriptor_list.append(descriptors)
        
    df_desc = pd.DataFrame(descriptor_list, columns=descriptor_names)
    return df_desc

# === Data Loading and Preparation ===
print("1. Loading and Preparing Data...")
try:
    # 1.1 Load data
    df = pd.read_csv(DATA_PATH)
    print(f"   Loaded {len(df)} samples.")
    
    # 1.2 Feature Generation using RDKit
    X_desc_df = generate_rdkit_descriptors(df[SMILES_COL])
    X_data = pd.concat([df.reset_index(drop=True), X_desc_df], axis=1).dropna()
    
    # 1.3 Target Variable
    X = X_data.drop(columns=[SMILES_COL, TARGET_PROPERTY])
    y = X_data[TARGET_PROPERTY]
    
    # Clean up non-numeric columns remaining (like index or identifiers)
    X = X.select_dtypes(include=np.number) 

except FileNotFoundError:
    print("FATAL ERROR: Data file not found. Using simulated data for demonstration.")
    # Fallback to simulation for code execution demo
    N = 1000
    X = pd.DataFrame(np.random.rand(N, 100), columns=[f'Desc_{i}' for i in range(100)])
    y = 200 + 10 * X['Desc_1'] + np.random.randn(N) * 5
    
    
# 1.4 Train/Test Split and Scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_x = StandardScaler()
X_train_scaled = scaler_x.fit_transform(X_train)
X_test_scaled = scaler_x.transform(X_test)

print(f"   Final feature shape: {X_train.shape}")
print("-" * 40)


# === 2. Model 1: XGBoost Regression ===
print("2. Training XGBoost Model (Ensemble Learning)...")

xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror', 
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=5, 
    random_state=42, 
    n_jobs=-1
)

xgb_model.fit(X_train_scaled, y_train)
xgb_predictions = xgb_model.predict(X_test_scaled)

xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_predictions))
xgb_r2 = r2_score(y_test, xgb_predictions)

print(f"   XGBoost Results:")
print(f"     RMSE: {xgb_rmse:.3f} (Lower is better)")
print(f"     R2 Score: {xgb_r2:.3f} (Closer to 1 is better)")
print("-" * 40)


# === 3. Model 2: Artificial Neural Network (ANN) ===
print("3. Training Neural Network (ANN) Model...")
N_FEATURES = X_train_scaled.shape[1]

ann_model = Sequential([
    Dense(256, activation='relu', input_shape=(N_FEATURES,)),
    Dropout(0.2),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1) # Output layer for regression
])

ann_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

ann_model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stopping],
    verbose=0
)

ann_predictions = ann_model.predict(X_test_scaled).flatten()

ann_rmse = np.sqrt(mean_squared_error(y_test, ann_predictions))
ann_r2 = r2_score(y_test, ann_predictions)

print(f"   ANN Results:")
print(f"     RMSE: {ann_rmse:.3f}")
print(f"     R2 Score: {ann_r2:.3f}")
print("-" * 40)


# === 4. Visualization and Comparison ===
print("4. Generating Comparison Plot...")

plt.figure(figsize=(12, 6))

# Plot 1: XGBoost Actual vs Predicted
plt.subplot(1, 2, 1)
plt.scatter(y_test, xgb_predictions, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Ideal Prediction')
plt.title(f'XGBoost: Melting Point Prediction (R2={xgb_r2:.3f})')
plt.xlabel(f'Actual {TARGET_PROPERTY}')
plt.ylabel(f'Predicted {TARGET_PROPERTY}')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: ANN Actual vs Predicted
plt.subplot(1, 2, 2)
plt.scatter(y_test, ann_predictions, alpha=0.6, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Ideal Prediction')
plt.title(f'ANN: Melting Point Prediction (R2={ann_r2:.3f})')
plt.xlabel(f'Actual {TARGET_PROPERTY}')
plt.ylabel(f'Predicted {TARGET_PROPERTY}')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/model_comparison.png')
plt.show()

# === 5. Saving Models ===
xgb_model.save_model('results/xgb_mp_predictor.json')
ann_model.save('results/ann_mp_predictor.h5')
print("5. Models and plot saved successfully.")