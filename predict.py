import joblib
import pandas as pd
import numpy as np

# Load the trained model
model = joblib.load("posture_model.pkl")

print("✅ Model loaded successfully!")
print(f"Model type: {type(model)}")

# Example 1: Test with sample data
print("\n" + "="*60)
print("EXAMPLE 1: Predict with sample data")
print("="*60)

# Create sample posture data (same features used in training)
sample_data = pd.DataFrame({
    'knee_angle': [85.5, 95.2, 78.3],
    'hip_angle': [90.0, 85.5, 92.1],
    'spine_angle': [88.2, 110.5, 91.0],
    'shoulder_angle': [85.0, 120.3, 88.5],
    'elbow_angle': [95.5, 115.2, 98.0]
})

print("\nSample Data:")
print(sample_data)

predictions = model.predict(sample_data)
probabilities = model.predict_proba(sample_data)

print("\nPredictions:")
for i, pred in enumerate(predictions):
    label = "❌ Incorrect Form" if pred == 1 else "✅ Correct Form"
    confidence = probabilities[i][pred] * 100
    print(f"  Sample {i+1}: {label} (Confidence: {confidence:.1f}%)")

# Example 2: Load your actual dataset and make predictions
print("\n" + "="*60)
print("EXAMPLE 2: Predict on your dataset")
print("="*60)

df = pd.read_csv("final_dataset.csv")
print(f"\nTotal samples in dataset: {len(df)}")

# Extract features only
features = ['knee_angle', 'hip_angle', 'spine_angle', 'shoulder_angle', 'elbow_angle']
X = df[features]

# Make predictions
all_predictions = model.predict(X)
all_probabilities = model.predict_proba(X)

# Count results
correct = (all_predictions == 0).sum()
incorrect = (all_predictions == 1).sum()

print(f"\n📊 Results on entire dataset:")
print(f"  ✅ Correct Form: {correct} samples")
print(f"  ❌ Incorrect Form: {incorrect} samples")

# Show first 10 predictions
print(f"\nFirst 10 predictions:")
for i in range(min(10, len(X))):
    label = "Incorrect" if all_predictions[i] == 1 else "Correct"
    confidence = all_probabilities[i][all_predictions[i]] * 100
    print(f"  {i+1}. {label} (Confidence: {confidence:.1f}%)")

# Example 3: Check model accuracy on the data
print("\n" + "="*60)
print("EXAMPLE 3: Model Accuracy")
print("="*60)

if 'error_type' in df.columns:
    # Create target variable
    df['target'] = df['error_type'].apply(lambda x: 0 if x == 'none' or x == 'correct' else 1)
    y_true = df["target"]
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_true, all_predictions)
    precision = precision_score(y_true, all_predictions, zero_division=0)
    recall = recall_score(y_true, all_predictions, zero_division=0)
    f1 = f1_score(y_true, all_predictions, zero_division=0)
    
    print(f"\nAccuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")

print("\n✨ Done! You can now use this model for prediction.")
