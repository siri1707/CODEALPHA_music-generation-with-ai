import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pickle
from keras.models import load_model
from music21 import stream, note, chord
import random
from midi2audio import FluidSynth

# --- Function to generate music ---
def generate_music():
    genre = genre_var.get()
    num_notes = int(notes_var.get())
    temperature = float(temp_var.get())

    try:
        model = load_model(f"output/music_model_{genre}.keras")
        with open(f"data/processed/notes_{genre}.pkl", "rb") as f:
            notes = pickle.load(f)
    except:
        messagebox.showerror("Error", "Model or notes file not found for this genre!")
        return

    note_names = sorted(set(notes))
    note_to_int = {n:i for i,n in enumerate(note_names)}
    int_to_note = {i:n for n,i in note_to_int.items()}

    sequence_length = 100
    start_index = random.randint(0, len(notes)-sequence_length-1)
    pattern = notes[start_index:start_index+sequence_length]
    prediction_output = []

    for i in range(num_notes):
        x = np.reshape([note_to_int[n] for n in pattern], (1, sequence_length, 1))
        x = x / float(len(note_names))
        prediction = model.predict(x, verbose=0)[0]

        # Temperature sampling
        prediction = np.log(prediction + 1e-8) / temperature
        prediction = np.exp(prediction) / np.sum(np.exp(prediction))
        index = np.random.choice(len(prediction), p=prediction)
        result = int_to_note[index]
        prediction_output.append(result)
        pattern.append(result)
        pattern = pattern[1:]

    # Convert to MIDI
    output_notes = []
    for element in prediction_output:
        if '.' in element or element.isdigit():
            notes_in_chord = element.split('.')
            chord_notes = [note.Note(int(n)) for n in notes_in_chord]
            output_notes.append(chord.Chord(chord_notes))
        else:
            output_notes.append(note.Note(element))

    midi_stream = stream.Stream(output_notes)
    midi_file = f"output/generated_{genre}.mid"
    midi_stream.write('midi', fp=midi_file)

    # Convert to WAV
    fs = FluidSynth()
    wav_file = f"output/generated_{genre}.wav"
    fs.midi_to_audio(midi_file, wav_file)

    messagebox.showinfo("Success", f"Music generated!\nMIDI: {midi_file}\nWAV: {wav_file}")

# --- Build GUI ---
root = tk.Tk()
root.title("Music Generation AI")

tk.Label(root, text="Select Genre:").grid(row=0, column=0, padx=5, pady=5)
genre_var = tk.StringVar(value="classical")
ttk.Combobox(root, textvariable=genre_var, values=["classical","jazz","pop"]).grid(row=0, column=1, padx=5, pady=5)

tk.Label(root, text="Number of Notes:").grid(row=1, column=0, padx=5, pady=5)
notes_var = tk.StringVar(value="500")
tk.Entry(root, textvariable=notes_var).grid(row=1, column=1, padx=5, pady=5)

tk.Label(root, text="Creativity (Temperature):").grid(row=2, column=0, padx=5, pady=5)
temp_var = tk.StringVar(value="1.0")
tk.Entry(root, textvariable=temp_var).grid(row=2, column=1, padx=5, pady=5)

tk.Button(root, text="Generate Music", command=generate_music).grid(row=3, column=0, columnspan=2, pady=10)

root.mainloop()
