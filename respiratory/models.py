"""Class-weighted MFCC + SVM and Log-Mel + CNN baselines."""

import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from respiratory import LABELS

SEED = 2026
EPOCHS = 14
BATCH = 64
SVM_C = 4.0
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.0001


class RespiratoryCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.AvgPool2d((2, 2)),
            nn.Conv2d(1, 12, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )
        # Preserve coarse frequency bands while summarizing across time.
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(48 * 3 * 2, len(LABELS)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        pooled = torch.cat([h.mean(3).flatten(1), h.amax(3).flatten(1)], dim=1)
        return self.classifier(pooled)


def fit_svm(x: np.ndarray, y: np.ndarray):
    return make_pipeline(
        StandardScaler(),
        SVC(C=SVM_C, gamma="scale", kernel="rbf", class_weight="balanced", cache_size=256),
    ).fit(x, y)


def fit_cnn(
    x: np.ndarray, y: np.ndarray, device: str, *, seed: int = SEED
) -> tuple[RespiratoryCNN, list[float]]:
    torch.manual_seed(seed)
    # A fixed schedule avoids selecting on validation/test outcomes.
    model = RespiratoryCNN().to(device)
    counts = np.bincount(y, minlength=len(LABELS))
    if not np.all(counts):
        raise ValueError("CNN training requires all four classes")
    weights = torch.as_tensor(y.size / (len(LABELS) * counts), device=device, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-4)
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.as_tensor(x[:, None], device=device)
    targets = torch.as_tensor(y, device=device)
    losses = []
    for _ in range(EPOCHS):
        losses_for_epoch = 0.0
        for indices in torch.randperm(y.size, generator=generator, device="cpu").split(BATCH):
            batch_x = inputs[indices.to(device)]
            batch_y = targets[indices.to(device)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            losses_for_epoch += loss.detach().item() * indices.numel()
        scheduler.step()
        losses.append(losses_for_epoch / y.size)
    return model.eval(), losses


@torch.inference_mode()
def cnn_logits(model: RespiratoryCNN, x: np.ndarray) -> torch.Tensor:
    device = next(model.parameters()).device
    clips = torch.from_numpy(x[:, None])
    return torch.cat([model(batch.to(device)).cpu() for batch in clips.split(256)])


MODEL_SETTINGS = {
    "seed": SEED,
    "svm": {"C": SVM_C, "kernel": "rbf", "gamma": "scale", "class_weight": "balanced"},
    "cnn": {
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "schedule": "cosine anneal to 0.0001",
        "weight_decay": WEIGHT_DECAY,
        "loss": "inverse-frequency weighted cross entropy",
    },
}
