"""Tiny MLP and training wrapper for raw 44-element feature vectors."""
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(44))
        self.register_buffer('scale', torch.ones(44))
        self.fc1 = nn.Linear(44, 24)
        self.fc2 = nn.Linear(24, 12)
        self.classifier = nn.Linear(12, 2)

    def forward(self, x):
        x = (x - self.mean) / self.scale
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.classifier(x)


def train(model, loader, optimizer, device):
    """Run one MLP training epoch and return sample-weighted mean loss.

    This is the training algorithm; model.train() only switches PyTorch mode.
    Gradients are cleared for each batch, computed by autograd and applied once.
    """
    model.train()
    total_loss, examples = 0.0, 0
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        total_loss += loss.detach().item() * labels.size(0)
        examples += labels.size(0)
    if not examples:
        raise ValueError('Training loader is empty')
    return total_loss / examples


class MLPTrainer:
    """Train on train only; select by validation macro-F1, breaking ties by loss.

    fit accepts raw arrays, labels cold=0/hot=1. Best weights are restored.
    CNNTrainer inherits the same training implementation.
    """
    model_class, input_shape = MLP, (44,)

    def __init__(self, seed=42, device=None, learning_rate=1e-3):
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.seed, self.learning_rate = seed, learning_rate
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = self.model_class().to(self.device)

    def _data(self, x, y):
        x, y = torch.as_tensor(x, dtype=torch.float32).cpu(), torch.as_tensor(y).cpu()
        if tuple(x.shape[1:]) != self.input_shape or x.ndim != len(self.input_shape)+1:
            raise ValueError(f'Expected (N, {self.input_shape})')
        if not len(x) or y.shape != (len(x),) or not torch.isfinite(x).all():
            raise ValueError('Empty, inconsistent or nonfinite data')
        if not torch.all((y == 0) | (y == 1)):
            raise ValueError('Labels must be cold=0/hot=1')
        return TensorDataset(x, y.long())

    def _train_epoch(self, loader, optimizer):
        return train(self.model, loader, optimizer, self.device)

    def _normalize(self, train):
        x = train.tensors[0]
        self.model.mean.copy_(x.mean(0).to(self.device))
        std = x.std(0, correction=0)
        self.model.scale.copy_(torch.where(std < 1e-8, 1, std).to(self.device))

    @torch.no_grad()
    def _evaluate(self, loader):
        self.model.eval()
        total, ys, ps = 0., [], []
        for x, y in loader:
            logits = self.model(x.to(self.device))
            total += nn.functional.cross_entropy(logits, y.to(self.device), reduction='sum').item()
            ys.extend(y.tolist()); ps.extend(logits.softmax(1)[:, 1].cpu().tolist())
        y, p = np.array(ys), np.array(ps)
        pred = (p > .5).astype(int)
        return dict(loss=total/len(y), accuracy=float((pred == y).mean()),
                    balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                    macro_f1=float(f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)),
                    roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None)

    def fit(self, train_x, train_y, validation_x, validation_y, *, epochs=100,
            batch_size=32, patience=15, output='runs/mlp'):
        if min(epochs, batch_size, patience) < 1:
            raise ValueError('epochs, batch_size, patience must be positive')
        out = Path(output)
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError('Output must be new or empty')
        train, val = self._data(train_x, train_y), self._data(validation_x, validation_y)
        self._normalize(train)
        loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(self.seed))
        validation = DataLoader(val, batch_size=batch_size)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        best_key, stale, self.history = (-1., -float('inf')), 0, []
        for epoch in range(1, epochs+1):
            train_loss = self._train_epoch(loader, optimizer)
            metrics = self._evaluate(validation)
            self.history.append(dict(epoch=epoch, train_loss=train_loss,
                                     **{'validation_'+k: v for k, v in metrics.items()}))
            key = (metrics['macro_f1'], -metrics['loss'])
            if key > best_key:
                best_key, stale, self.best_epoch = key, 0, epoch
                best = copy.deepcopy(self.model.state_dict())
            else:
                stale += 1
            if stale >= patience:
                break
        self.model.load_state_dict(best)
        self.validation_metrics = self._evaluate(validation)
        out.mkdir(parents=True, exist_ok=True)
        config = dict(model=self.model_class.__name__, seed=self.seed, best_epoch=self.best_epoch,
                      epochs=epochs, batch_size=batch_size, patience=patience,
                      learning_rate=self.learning_rate, weight_decay=1e-4, labels={'cold': 0, 'hot': 1})
        torch.save(dict(state_dict={k: v.cpu() for k, v in self.model.state_dict().items()},
                        config=config), out/'best.pt')
        (out/'metrics.json').write_text(json.dumps(self.validation_metrics, indent=2))
        (out/'config.json').write_text(json.dumps(config, indent=2))
        with (out/'history.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(self.history[0])); w.writeheader(); w.writerows(self.history)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for key in ['train_loss', 'validation_loss']:
            axes[0].plot([r['epoch'] for r in self.history], [r[key] for r in self.history], label=key)
        axes[0].set(xlabel='Epoka', ylabel='Cross entropy'); axes[0].legend()
        axes[1].plot([r['epoch'] for r in self.history], [r['validation_macro_f1'] for r in self.history])
        axes[1].set(xlabel='Epoka', ylabel='Macro-F1 walidacji', ylim=(0, 1))
        fig.tight_layout(); fig.savefig(out/'training.png', dpi=150); plt.close(fig)
        return self.history

    def fit_features(self, features='features', **kwargs):
        root = Path(features)
        with np.load(root/'train_mlp.npz') as t, np.load(root/'validation_mlp.npz') as v:
            return self.fit(t['X'], t['y'], v['X'], v['y'], **kwargs)


def main(trainer_class=MLPTrainer, output='runs/mlp'):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', default='features'); p.add_argument('--output', default=output)
    p.add_argument('--epochs', type=int, default=100); p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--patience', type=int, default=15); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default=None)
    a = p.parse_args()
    t = trainer_class(seed=a.seed, device=a.device)
    t.fit_features(a.features, output=a.output, epochs=a.epochs, batch_size=a.batch_size, patience=a.patience)
    print(t.validation_metrics)


if __name__ == '__main__':
    main()
