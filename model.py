import torch
import torch.nn as nn

# =========================================================
# MODEL DEFINITION
# =========================================================
class HiggsMLP(nn.Module):
    """
    4-layer MLP for HIGGS binary classification.
    Input: 28 features
    Hidden 1: 300 neurons, ReLU
    Hidden 2: 300 neurons, ReLU
    Hidden 3: 100 neurons, ReLU
    Output:   1 neuron, raw logit (no activation)
    """
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28, 300)
        self.fc2 = nn.Linear(300, 300)
        self.fc3 = nn.Linear(300, 100)
        self.fc4 = nn.Linear(100, 1)  # output layer, raw logit
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)  # raw logit, no activation
        return x


# =========================================================
# TRAINING HYPERPARAMETERS
# =========================================================
LEARNING_RATE = 0.001
NUM_EPOCHS = 5

def build_model_and_optimizer(device):
    model = HiggsMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    return model, optimizer, loss_fn


# =========================================================
# PARAMETER COUNT VERIFICATION
# =========================================================
if __name__ == "__main__":
    model = HiggsMLP()
    total_params = sum(p.numel() for p in model.parameters())
    weight_params = sum(p.numel() for name, p in model.named_parameters() if "weight" in name)
    bias_params = sum(p.numel() for name, p in model.named_parameters() if "bias" in name)

    print(f"Total trainable parameters (weights + biases): {total_params}")
    print(f"Total weights (excluding biases):               {weight_params}")
    print(f"Total biases (== total neurons excl. input):     {bias_params}")

    # sanity check: probability of correct classification
    logit = torch.randn(1)
    prob = torch.sigmoid(logit)
    pred = prob > 0.5
    print(f"\nSanity check -- logit: {logit.item():.4f}, "
          f"probability: {prob.item():.4f}, predicted class: {int(pred.item())}")