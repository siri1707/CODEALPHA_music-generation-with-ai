# model.py
import numpy as np
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Activation
import pickle
import os

# -----------------------------
# Load preprocessed data
# -----------------------------
network_input = np.load("data/network_input.npy")
network_output = np.load("data/network_output.npy")

with open("data/notes.pkl", "rb") as f:
    notes = pickle.load(f)

note_names = sorted(set(notes))
n_vocab = len(note_names)

# -----------------------------
# Build the LSTM model
# -----------------------------
model = Sequential()
model.add(LSTM(512, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(512))
model.add(Dense(256))
model.add(Dropout(0.3))
model.add(Dense(n_vocab))
model.add(Activation('softmax'))

model.compile(loss='categorical_crossentropy', optimizer='rmsprop')

print(model.summary())

# -----------------------------
# Train the model
# -----------------------------
model.fit(network_input, network_output, epochs=100, batch_size=64)

# -----------------------------
# Save the trained model
# -----------------------------
os.makedirs("output", exist_ok=True)
model.save("output/music_model.h5")
print("Model saved to output/music_model.h5")
