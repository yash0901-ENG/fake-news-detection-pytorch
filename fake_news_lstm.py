import pandas as pd
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter

# --------------------
# Config
# --------------------
MAX_LEN = 250
BATCH_SIZE = 32
EPOCHS = 12
EMBED_DIM = 128
HIDDEN_DIM = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------
# Text preprocessing
# --------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

# --------------------
# Build vocab
# --------------------
def build_vocab(texts, min_freq=1):
    counter = Counter()
    for text in texts:
        counter.update(text.split())

    vocab = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

# --------------------
# Dataset
# --------------------
class NewsDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def encode(self, text):
        tokens = text.split()
        ids = [self.vocab.get(token, self.vocab["<unk>"]) for token in tokens][:MAX_LEN]
        ids += [0] * (MAX_LEN - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.encode(self.texts[idx]), torch.tensor(self.labels[idx], dtype=torch.float32)

# --------------------
# Model
# --------------------
class FakeNewsLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(
            EMBED_DIM,
            HIDDEN_DIM,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(HIDDEN_DIM * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        hidden = self.dropout(hidden)
        out = self.fc(hidden)
        return self.sigmoid(out).squeeze()

# --------------------
# Main
# --------------------
def main():
    print("Loading data...")
    df = pd.read_csv("fake_news.csv")

    # Clean text
    df["text"] = df["text"].astype(str).apply(clean_text)

    # Convert labels to numeric if needed
    if df["label"].dtype == object:
        df["label"] = df["label"].str.lower().map({
            "fake": 1,
            "real": 0,
            "false": 1,
            "true": 0
        })

    # Drop invalid rows
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    # Build vocab from training text
    vocab = build_vocab(X_train)

    # Create datasets and loaders
    train_ds = NewsDataset(X_train.tolist(), y_train.tolist(), vocab)
    test_ds = NewsDataset(X_test.tolist(), y_test.tolist(), vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Model
    model = FakeNewsLSTM(len(vocab)).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    print("Training on", DEVICE)

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} — Loss: {total_loss:.4f}")

    print("Training complete.")

    # Evaluation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = (model(x) > 0.5).float()
            correct += (preds == y).sum().item()
            total += y.size(0)

    print(f"Test Accuracy: {correct/total:.4f}")

if __name__ == "__main__":
    main()

