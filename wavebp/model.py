"""WaveBP for transductive node classification."""
import copy
from pathlib import Path

import torch
from torch import nn

from .adaptation import adapt_decoder
from .backbone import load_backbone
from .decoder import WaveDecoder
from .encoder import WaveEncoder, build_signals
from .graph import GFMGraph, build_gfm_ops, set_seed_gfm
from .inference import first_pass


class WaveBP(nn.Module):
    """Predict from labeled context nodes. Adaptation always starts from a fresh decoder copy."""

    def __init__(self, encoder, backbone, decoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.backbone = backbone.requires_grad_(False).eval()
        self.decoder = decoder.eval()

    @classmethod
    def from_pretrained(cls, directory, device="cuda"):
        """Read the three original checkpoints with strict state-dict matching."""
        directory = Path(directory)
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. For small graphs try device='cpu'.")
        backbone = load_backbone(directory / "flagship_cpt_tabdpt.pt", device)
        state = torch.load(directory / "dualwfv3_8_sh.pt", weights_only=True, map_location="cpu")
        encoder = WaveEncoder(rank_mode=state["rank_mode"])
        encoder.load_state_dict(state["enc_state_dict"], strict=True)
        decoder = WaveDecoder.from_checkpoint(directory / "wavebp_sl_scale_l.pt")
        return cls(encoder, backbone, decoder).to(device).eval()

    @torch.inference_mode(False)
    def predict(
        self,
        x,
        edge_index,
        y,
        train_mask,
        *,
        num_classes,
        val_mask=None,
        epochs=0,
        seed=42,
        binary_auc=False
    ):
        """Return first-pass, frozen and selected probabilities for every node.

        Labels outside train_mask are ignored except for validation during adaptation.
        The class vocabulary is specified by num_classes. Use -1 for unknown labels.
        epochs=0 performs no gradient updates. The validation set selects the decoder state when epochs > 0.
        """
        device = next(self.encoder.parameters()).device
        if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
            raise ValueError("x must have shape [num_nodes, num_features].")
        n = x.size(0)
        if edge_index.ndim != 2 or edge_index.size(0) != 2 or edge_index.dtype != torch.long:
            raise ValueError("edge_index must be an int64 matrix of shape [2, num_edges].")
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n):
            raise ValueError("Edge endpoint outside the node range.")
        if epochs < 0 or num_classes < 2 or (binary_auc and num_classes != 2):
            raise ValueError("Check epochs, num_classes and binary_auc.")
        if train_mask.dtype != torch.bool or train_mask.shape != (n,) or train_mask.sum() < 4:
            raise ValueError("Provide a Boolean training mask with at least four labeled nodes.")
        if y.numel() != n or y.is_floating_point() or y.is_complex():
            raise ValueError("y must hold one integer label per node.")
        train_mask = train_mask.to(device)
        val = torch.zeros_like(train_mask)
        if epochs:
            if (
                val_mask is None
                or val_mask.dtype != torch.bool
                or val_mask.shape != (n,)
                or not val_mask.any()
            ):
                raise ValueError("Adaptation requires a nonempty Boolean validation mask.")
            val = val_mask.to(device)
            if (val & train_mask).any():
                raise ValueError("Training and validation sets overlap.")
        y = y.reshape(-1).to(device=device, dtype=torch.long)
        known = y[train_mask | val]
        if known.min() < 0 or known.max() >= num_classes:
            raise ValueError("Context and validation labels must lie in [0, num_classes).")
        if torch.bincount(y[train_mask], minlength=num_classes).max() < 2:
            raise ValueError("Need at least two nonempty out-of-fold partitions.")
        if epochs and torch.bincount(y[train_mask], minlength=num_classes).gt(0).sum() < 2:
            raise ValueError("Decoder adaptation requires at least two context classes.")
        set_seed_gfm(seed)
        self.eval()
        with torch.no_grad():
            g = GFMGraph(
                x.float(), edge_index, y.masked_fill(~train_mask, -1), n, train_mask, val
            ).to(device)
            ops = build_gfm_ops(g, device)
            signals = build_signals(g, ops, device)
            batch = first_pass(
                self.backbone,
                self.encoder,
                signals,
                g,
                ops,
                num_classes,
                device,
                k_folds=4,
                seed=seed,
            )
            del signals
            p0 = batch["probabilities"]
            row, hidden, geom = batch["row_states"], batch["context_states"], batch["geometry"]
        if epochs:
            g.y = y.masked_fill(~(train_mask | val), -1)
            with torch.enable_grad():
                result = adapt_decoder(
                    copy.deepcopy(self.decoder),
                    g,
                    ops,
                    geom,
                    row,
                    hidden,
                    p0,
                    num_classes,
                    binary_auc,
                    device,
                    epochs,
                    seed,
                )
        else:
            with torch.no_grad():
                frozen, _ = self.decoder(row, hidden, p0, train_mask, g.y, geom, ops)
            result = {"frozen": frozen, "selected": frozen, "best_ep": 0}
        return {
            "first_pass": p0,
            "frozen": result["frozen"].softmax(-1),
            "prediction": result["selected"].softmax(-1),
            "epoch": result["best_ep"],
            "view_weights": batch["weights"],
        }
