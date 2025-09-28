# preprocess.py

from music21 import converter, instrument, note, chord
import glob
import numpy as np
import pickle
import os

# -----------------------------
# 1. Parse MIDI Files
# -----------------------------
notes = []

# Path to MIDI files
midi_files_path = "data/midi_files/*.mid"

for file in glob.glob(midi_files_path):
    try:
        midi = converter.parse(file)
        print(f"Parsing {file}...")
        parts = instrument.partitionByInstrument(midi)
        notes_to_parse = parts.parts[0].recurse() if parts else midi.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                # Store chords as string of note integers separated by '.'
                notes.append('.'.join(str(n) for n in element.normalOrder))

    except Exception as e:
        print(f"Error parsing {file}: {e}")

print(f"Total notes/chords parsed: {len(notes)}")

# -----------------------------
# 2. Save notes for later use
# -----------------------------
os.makedirs("data", exist_ok=True)
with open('data/notes.pkl', 'wb') as f:
    pickle.dump(notes, f)
print("Saved notes to data/notes.pkl")

# -----------------------------
# 3. Map notes to integers
# -----------------------------
note_names = sorted(set(notes))
note_to_int = {n: i for i, n in enumerate(note_names)}
int_to_note = {i: n for n, i in note_to_int.items()}

n_vocab = len(note_names)
print(f"Total unique notes/chords (vocab size): {n_vocab}")

# -----------------------------
# 4. Create input/output sequences
# -----------------------------
sequence_length = 100
network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    seq_in = notes[i:i + sequence_length]
    seq_out = notes[i + sequence_length]
    network_input.append([note_to_int[n] for n in seq_in])
    network_output.append(note_to_int[seq_out])

n_patterns = len(network_input)
print(f"Total sequences created: {n_patterns}")

# -----------------------------
# 5. Reshape and normalize input for LSTM
# -----------------------------
network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
network_input = network_input / float(n_vocab)  # normalize
network_output = np.eye(n_vocab)[network_output]  # one-hot encode output

print("Preprocessing complete!")
print(f"network_input shape: {network_input.shape}")
print(f"network_output shape: {network_output.shape}")

# -----------------------------
# 6. Save prepared sequences for training
# -----------------------------
with open('data/network_input.npy', 'wb') as f:
    np.save(f, network_input)

with open('data/network_output.npy', 'wb') as f:
    np.save(f, network_output)

print("Saved network_input and network_output to data/ folder")
