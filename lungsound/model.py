"""The thesis architecture, now given a sequence over time instead of one averaged vector."""
import torch
from torch import nn
from transformers import BertConfig, BertModel

MAX_STEPS = 512


class AudioTransformerClassifier(nn.Module):
    def __init__(self, n_classes, input_dim=768, hidden_dim=256, n_layers=4, n_heads=8):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.transformer = BertModel(BertConfig(
            vocab_size=1, hidden_size=hidden_dim, num_hidden_layers=n_layers, num_attention_heads=n_heads,
            intermediate_size=hidden_dim * 4, max_position_embeddings=MAX_STEPS), add_pooling_layer=False)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, n_classes))

    def forward(self, x, mask):
        """x: (batch, steps, input_dim); mask: (batch, steps), 1 for real steps and 0 for padding."""
        h = self.transformer(inputs_embeds=self.projection(x), attention_mask=mask).last_hidden_state
        mask = mask.unsqueeze(-1).to(h.dtype)
        return self.classifier((h * mask).sum(1) / mask.sum(1))


def collate(sequences):
    """Pad a list of (steps, d) arrays into one batch with its mask."""
    tensors = [torch.as_tensor(s[:MAX_STEPS]) for s in sequences]
    x = nn.utils.rnn.pad_sequence(tensors, batch_first=True)
    mask = torch.zeros(x.shape[:2], dtype=torch.long)
    for i, t in enumerate(tensors):
        mask[i, :len(t)] = 1
    return x, mask
