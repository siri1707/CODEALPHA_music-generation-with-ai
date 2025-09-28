import sys
import numpy as np
from keras.models import load_model
from music21 import stream, note, chord
import pickle
import random
import os

# --- Optional audio playback ---
try:
    import simpleaudio as sa
    PLAY_AUDIO = True
except ImportError:
    PLAY_AUDIO = False

# --- MIDI to Audio ---
from midi2audio import FluidSynth

# --- Temperature-based sampling ---
def sample_with_temperature(predictions, temperature=1.0):
    predictions = np.asarray(predictions).astype('float64')
    predictions = np.log(predictions + 1e-8) / temperature
    exp_preds = np.exp(predictions)
    predictions = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, predictions, 1)
    return np.argmax(probas)

# --- User Inputs ---
genre = sys.argv[1] if len(sys.argv) > 1 else "classical"
num_notes = int(sys.argv[2]) if len(sys.argv) > 2 else 500
temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

# --- Determine model file path ---
possible_paths = [
    f"output/music_model_{genre}.keras",
    f"output/music_model_{genre}.h5",
    "output/music_model.h5"
]

model_path = None
for path in possible_paths:
    if os.path.exists(path):
        model_path = path
        break

if model_path is None:
    raise FileNotFoundError(f"No model found for genre '{genre}'. Checked paths: {possible_paths}")

print(f"Loading model from {model_path}...")
model = load_model(model_path)

# --- Load notes ---
notes_file = f"data/processed/notes_{genre}.pkl"
if not os.path.exists(notes_file):
    notes_file = "data/notes.pkl"

with open(notes_file, "rb") as f:
    notes = pickle.load(f)

note_names = sorted(set(notes))
note_to_int = {n:i for i,n in enumerate(note_names)}
int_to_note = {i:n for n,i in note_to_int.items()}

sequence_length = 100
start_index = random.randint(0, len(notes)-sequence_length-1)
pattern = notes[start_index:start_index+sequence_length]
prediction_output = []

# --- Generate notes ---
for i in range(num_notes):
    x = np.reshape([note_to_int[n] for n in pattern], (1, sequence_length, 1))
    x = x / float(len(note_names))
    prediction = model.predict(x, verbose=0)[0]
    index = sample_with_temperature(prediction, temperature)
    result = int_to_note[index]
    prediction_output.append(result)
    pattern.append(result)
    pattern = pattern[1:]

# --- Convert to MIDI ---
output_notes = []
for element in prediction_output:
    if '.' in element or element.isdigit():
        notes_in_chord = element.split('.')
        chord_notes = [note.Note(int(n)) for n in notes_in_chord]
        output_notes.append(chord.Chord(chord_notes))
    else:
        output_notes.append(note.Note(element))

midi_stream = stream.Stream(output_notes)
midi_file_path = f"../output/generated_{genre}.mid"
midi_stream.write('midi', fp=midi_file_path)
print(f"MIDI file saved to {midi_file_path}")

# --- Convert MIDI to WAV ---
soundfont_path = "../soundfonts/FluidR3_GM.sf2"  # put your .sf2 here
if os.path.exists(soundfont_path):
    wav_file_path = midi_file_path.replace(".mid", ".wav")
    fs = FluidSynth(soundfont_path)
    fs.midi_to_audio(midi_file_path, wav_file_path)
    print(f"WAV file saved to {wav_file_path}")

    # --- Optional playback ---
    if PLAY_AUDIO:
        wave_obj = sa.WaveObject.from_wave_file(wav_file_path)
        play_obj = wave_obj.play()
        play_obj.wait_done()
else:
    print("SoundFont not found. Skipping WAV conversion.")
