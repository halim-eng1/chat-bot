import json
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam

# Load intents
print("Loading intents.json...")
with open('intents.json', 'r', encoding='utf-8') as file:
    intents = json.load(file)

# Prepare training data
patterns = []
tags = []

for intent in intents['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern)
        tags.append(intent['tag'])

print(f"Total patterns: {len(patterns)}")
print(f"Unique intents: {len(set(tags))}")

# Vectorize patterns using TfidfVectorizer
print("\nVectorizing patterns...")
vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
X = vectorizer.fit_transform(patterns).toarray()

# Encode labels
print("Encoding labels...")
encoder = LabelEncoder()
y = encoder.fit_transform(tags)

# Convert to categorical
y_categorical = keras.utils.to_categorical(y, num_classes=len(encoder.classes_))

print(f"\nInput shape: {X.shape}")
print(f"Output shape: {y_categorical.shape}")
print(f"Classes: {encoder.classes_}")

# Build the model
print("\nBuilding the model...")
model = Sequential([
    Dense(128, input_shape=(X.shape[1],), activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(len(encoder.classes_), activation='softmax')
])

# Compile the model
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=0.001),
    metrics=['accuracy']
)

model.summary()

# Train the model
print("\nTraining the model...")
history = model.fit(
    X, y_categorical,
    epochs=200,
    batch_size=8,
    verbose=1,
    validation_split=0.2
)

# Save the model
print("\nSaving model and artifacts...")
model.save('chat_model.h5')
print("Model saved as chat_model.h5")

# Save vectorizer
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
print("Vectorizer saved as vectorizer.pkl")

# Save encoder
with open('encoder.pkl', 'wb') as f:
    pickle.dump(encoder, f)
print("Encoder saved as encoder.pkl")

# Test the model
print("\n" + "="*50)
print("Testing the model with sample inputs:")
print("="*50)

test_patterns = ["السلام عليكم", "عايز اطلب", "الأسعار ايه", "مع السلامة"]
for test_pattern in test_patterns:
    test_vec = vectorizer.transform([test_pattern]).toarray()
    prediction = model.predict(test_vec, verbose=0)
    predicted_tag = encoder.inverse_transform([np.argmax(prediction)])
    confidence = np.max(prediction)
    print(f"\nInput: '{test_pattern}'")
    print(f"Predicted Intent: {predicted_tag[0]} (Confidence: {confidence:.2%})")

print("\n" + "="*50)
print("Training completed successfully!")
print("="*50)
