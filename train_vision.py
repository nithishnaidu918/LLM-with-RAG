"""Train a fast.ai classification head on frozen CLIP image embeddings."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from vision import embedding, read_photo


def train(root, output, epochs):
    from fastai.data.core import DataLoaders
    from fastai.learner import Learner
    from fastai.metrics import accuracy

    labels = sorted(p.name for p in (root/"train").iterdir() if p.is_dir())
    if len(labels) < 2:
        raise ValueError("Supply at least two training classes.")
    def dataset(split):
        features, targets = [], []
        for i, label in enumerate(labels):
            paths = sorted(p for p in (root/split/label).glob("*")
                           if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            if not paths:
                raise ValueError(f"Missing images in {split}/{label}")
            for p in paths:
                features.append(embedding(read_photo(p.read_bytes())))
                targets.append(i)
        return TensorDataset(torch.cat(features), torch.tensor(targets))
    train_set, valid_set = dataset("train"), dataset("valid")
    loaders = DataLoaders.from_dsets(train_set, valid_set, bs=min(32,len(train_set)),
                                     num_workers=0, device=torch.device("cpu"))
    head = torch.nn.Linear(train_set.tensors[0].shape[1], len(labels))
    learner = Learner(loaders, head, loss_func=torch.nn.CrossEntropyLoss(), metrics=accuracy)
    learner.fit(epochs, lr=0.01)
    print("Validation loss and accuracy:", learner.validate())
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(labels=labels, weight=head.weight.detach(), bias=head.bias.detach()), output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/vision/head.pt"))
    p.add_argument("--epochs", type=int, default=15)
    a = p.parse_args()
    train(a.root, a.out, a.epochs)
