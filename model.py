"""MambaVision backbone with optional text feature fusion for multimodal classification."""

import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification

from config import CONFIG


class MultimodalMambaVision(nn.Module):
    """MambaVision + text embedding fusion.

    When use_text=True, vision features are concatenated with projected text
    embeddings before the classification head.  When use_text=False, the model
    behaves identically to the original MambaVision classifier.
    """

    def __init__(self, num_labels, id2label, label2id, use_text=True):
        super().__init__()
        self.use_text = use_text

        self.backbone = AutoModelForImageClassification.from_pretrained(
            CONFIG["backbone"],
            trust_remote_code=True,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )
        self.backbone.config.num_labels = num_labels
        self.backbone.config.id2label = id2label
        self.backbone.config.label2id = label2id

        if hasattr(self.backbone, "model") and hasattr(self.backbone.model, "head"):
            vis_dim = self.backbone.model.head.in_features
            self.backbone.model.head = nn.Identity()
        else:
            raise RuntimeError("Cannot find the classification head on this backbone")

        self.vis_dim = vis_dim

        if use_text:
            text_dim = CONFIG["text_embed_dim"]
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, vis_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            self.classifier = nn.Linear(vis_dim * 2, num_labels)
        else:
            self.text_proj = None
            self.classifier = nn.Linear(vis_dim, num_labels)

    def forward(self, images, text_emb=None):
        outputs = self.backbone(tensor=images)
        vis_features = outputs["logits"] if isinstance(outputs, dict) else outputs.logits

        if self.use_text and text_emb is not None:
            text_features = self.text_proj(text_emb)
            fused = torch.cat([vis_features, text_features], dim=-1)
        else:
            fused = vis_features

        return self.classifier(fused)


def load_model(num_labels, id2label, label2id, use_text=True):
    return MultimodalMambaVision(
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        use_text=use_text,
    )
