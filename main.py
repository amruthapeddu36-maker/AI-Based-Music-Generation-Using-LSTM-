
import os
import glob
import numpy as np
import pretty_midi
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. BASIC CONFIGURATION
# ==========================================

DATA_DIR = "midi_data"
OUTPUT_DIR = "output"

SEQUENCE_LENGTH = 32
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. CREATE SAMPLE MIDI DATA IF EMPTY
# ==========================================

def create_sample_data():

    files = glob.glob(os.path.join(DATA_DIR, "*.mid"))

    if files:
        print("MIDI training files found:", len(files))
        return

    print("No MIDI files found.")
    print("Creating demonstration MIDI dataset...")

    melodies = [
        [60, 62, 64, 65, 67, 65, 64, 62],
        [60, 64, 67, 72, 67, 64, 60, 64],
        [65, 67, 69, 72, 69, 67, 65, 60],
        [60, 62, 67, 69, 67, 62, 60, 55],
        [67, 69, 71, 72, 74, 72, 71, 67],
        [60, 63, 65, 67, 70, 67, 65, 63],
    ]

    for i, melody in enumerate(melodies):

        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)

        for j, pitch in enumerate(melody):

            note = pretty_midi.Note(
                velocity=100,
                pitch=pitch,
                start=j * 0.5,
                end=(j + 1) * 0.5
            )

            instrument.notes.append(note)

        midi.instruments.append(instrument)

        midi.write(
            os.path.join(DATA_DIR, f"sample_{i}.mid")
        )

    print("Sample MIDI files created successfully!")


# ==========================================
# 3. COLLECT AND PREPROCESS MIDI DATA
# ==========================================

def load_midi_data():

    files = (
        glob.glob(os.path.join(DATA_DIR, "*.mid"))
        + glob.glob(os.path.join(DATA_DIR, "*.midi"))
    )

    all_notes = []

    print("\nLoading MIDI files...")

    for file in files:

        try:

            midi = pretty_midi.PrettyMIDI(file)

            if not midi.instruments:
                continue

            # Select instrument containing most notes
            instrument = max(
                midi.instruments,
                key=lambda x: len(x.notes)
            )

            notes = sorted(
                instrument.notes,
                key=lambda x: x.start
            )

            pitches = [note.pitch for note in notes]

            all_notes.extend(pitches)

            print(
                "Loaded:",
                os.path.basename(file),
                "Notes:",
                len(pitches)
            )

        except Exception as e:

            print("Could not load:", file, e)

    if len(all_notes) < SEQUENCE_LENGTH + 1:

        raise ValueError(
            "Not enough MIDI notes. Add more MIDI files."
        )

    print("Total notes collected:", len(all_notes))

    return all_notes


# ==========================================
# 4. PREPARE SEQUENCES FOR TRAINING
# ==========================================

class MusicDataset(Dataset):

    def __init__(self, notes):

        self.notes = notes

        self.sequences = []

        for i in range(
            len(notes) - SEQUENCE_LENGTH
        ):

            sequence = notes[
                i:i + SEQUENCE_LENGTH
            ]

            target = notes[
                i + SEQUENCE_LENGTH
            ]

            self.sequences.append(
                (sequence, target)
            )

    def __len__(self):

        return len(self.sequences)

    def __getitem__(self, index):

        sequence, target = self.sequences[index]

        return (
            torch.tensor(sequence, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )


# ==========================================
# 5. BUILD LSTM DEEP LEARNING MODEL
# ==========================================

class MusicLSTM(nn.Module):

    def __init__(self):

        super(MusicLSTM, self).__init__()

        self.embedding = nn.Embedding(
            128, 64
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(
            128, 128
        )

    def forward(self, x):

        x = self.embedding(x)

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        output = self.fc(output)

        return output


# ==========================================
# 6. TRAIN THE MODEL
# ==========================================

def train_model(model, loader):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nStarting LSTM training...\n")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for sequences, targets in loader:

            sequences = sequences.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(sequences)

            loss = criterion(
                outputs,
                targets
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f}"
        )

    print("\nModel training completed!")


# ==========================================
# 7. GENERATE NEW MUSIC
# ==========================================

def generate_music(model, notes):

    model.eval()

    sequence = notes[-SEQUENCE_LENGTH:]

    generated_notes = []

    print("\nGenerating new music...")

    with torch.no_grad():

        for _ in range(100):

            x = torch.tensor(
                [sequence],
                dtype=torch.long
            ).to(device)

            predictions = model(x)

            # Sample from predicted probabilities
            probabilities = torch.softmax(
                predictions[0] / 1.0,
                dim=0
            )

            next_note = torch.multinomial(
                probabilities,
                1
            ).item()

            generated_notes.append(next_note)

            sequence = sequence[1:] + [next_note]

    print("Generated notes:", len(generated_notes))

    return generated_notes


# ==========================================
# 8. CONVERT GENERATED NOTES INTO MIDI
# ==========================================

def save_midi(notes):

    midi = pretty_midi.PrettyMIDI(
        initial_tempo=120
    )

    instrument = pretty_midi.Instrument(
        program=0
    )

    for i, pitch in enumerate(notes):

        note = pretty_midi.Note(
            velocity=100,
            pitch=int(pitch),
            start=i * 0.5,
            end=(i + 1) * 0.5
        )

        instrument.notes.append(note)

    midi.instruments.append(instrument)

    output_path = os.path.join(
        OUTPUT_DIR,
        "generated_music.mid"
    )

    midi.write(output_path)

    print("\nMusic saved successfully!")
    print("File location:", output_path)


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 45)
    print(" AI MUSIC GENERATION USING LSTM")
    print("=" * 45)

    # Create demo data if needed
    create_sample_data()

    # Load and preprocess MIDI files
    notes = load_midi_data()

    # Prepare dataset
    dataset = MusicDataset(notes)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print("Training sequences:", len(dataset))

    # Create model
    model = MusicLSTM().to(device)

    print("\nLSTM Model:")
    print(model)

    # Train model
    train_model(model, loader)

    # Generate music
    new_music = generate_music(
        model,
        notes
    )

    # Save generated MIDI
    save_midi(new_music)

    # Save trained model
    torch.save(
        model.state_dict(),
        os.path.join(OUTPUT_DIR, "music_model.pth")
    )

    print("\n===================================")
    print("       PROJECT COMPLETED!")
    print("===================================")


if __name__ == "__main__":
    main()
