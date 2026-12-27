"""Run WaveBP on a graph or exercise the complete architecture with random weights."""
import argparse
import warnings
from pathlib import Path

import torch

from . import WaveBP, WaveDecoder, WaveEncoder
from .backbone import PureTabDPT


def smoke():
    """Use the same layer dimensions as the checkpoints. This checks shapes only."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    config = dict(
        max_num_classes=16,
        regression_bin_count=2048,
        emsize=512,
        nlayers=32,
        max_num_features=128,
        n_thinking_rows=64,
        clip_n_sigma=8,
        y_encoder_dim=128,
        nhead=8,
        ff_dim=512,
        min_eval_context=64,
        max_eval_context=1048576,
    )
    model = WaveBP(WaveEncoder(), PureTabDPT(None, {"model": config}), WaveDecoder())
    idx = torch.arange(48)
    edge_index = torch.stack([idx.repeat(2), torch.cat([idx.roll(1), idx.roll(5)])])
    x = torch.randn(48, 16)
    context = idx < 24
    y = (idx % 3).masked_fill(~context, -1)
    result = model.predict(x, edge_index, y, context, num_classes=3)
    probs = result["prediction"]
    assert probs.shape == (48, 3) and torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(1), torch.ones(48))
    assert len(result["view_weights"]) == 8
    print("WaveBP CPU check passed | 48 nodes | 8 views | 3 classes | random weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="CPU shape check, no files required")
    parser.add_argument("--graph", type=Path, help="PyTorch graph dictionary")
    parser.add_argument(
        "--checkpoints", type=Path, help="Directory with the three pretrained components"
    )
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--classes", type=int)
    parser.add_argument("--epochs", type=int, default=0, help="Decoder adaptation budget")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--binary-auc", action="store_true", help="Use ROC-AUC for binary validation"
    )
    parser.add_argument("--out", type=Path, help="Optional path for output probabilities")
    args = parser.parse_args()
    if args.smoke:
        if args.graph or args.checkpoints or args.out or args.epochs:
            parser.error("--smoke is a standalone CPU check")
        with warnings.catch_warnings(), torch.sparse.check_sparse_tensor_invariants():
            warnings.filterwarnings(
                "ignore", message="Sparse CSR tensor support is in beta state.*"
            )
            return smoke()
    if args.graph is None or args.checkpoints is None or args.classes is None:
        parser.error("Specify --graph, --checkpoints and --classes, or run --smoke.")
    if args.out and args.out.exists():
        parser.error("Output already exists. Choose a new path.")
    data = torch.load(args.graph, weights_only=True, map_location="cpu")
    if not 0 <= args.split < len(data["splits"]):
        parser.error("Split index is out of range")
    split = data["splits"][args.split]
    model = WaveBP.from_pretrained(args.checkpoints, args.device)
    result = model.predict(
        data["x"],
        data["edge_index"],
        data["y"],
        split["train_mask"],
        val_mask=split.get("val_mask"),
        num_classes=args.classes,
        epochs=args.epochs,
        seed=42 + args.split,
        binary_auc=args.binary_auc,
    )
    print(
        f"Probability matrix {tuple(result['prediction'].shape)} | selected epoch {result['epoch']}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as out:
            torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in result.items()}, out)


if __name__ == "__main__":
    main()
