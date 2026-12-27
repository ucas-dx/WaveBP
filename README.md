<div align="center">
  <img src="assets/wavebp.png" width="190" alt="WaveBP: a seven-node graph with a coral hub woven into a blue and turquoise W">
  <h1>WaveBP</h1>
  <strong>An In-Context Graph Foundation Model via Wave Encoding and Decoding</strong>
  <br><br>
  <a href="#one-edge-two-roles">Intuition</a> &nbsp; · &nbsp;
  <a href="#architecture">Architecture</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#predict-on-a-graph">Inference</a> &nbsp; · &nbsp;
  <a href="#inside-the-model">Source guide</a>
</div>

<br>

**Tabular inference changes what an edge can convey.** WaveBP uses the graph once to decide which attributes to preserve, then revisits its edges to interpret the predictions of a frozen tabular foundation model.

<p align="center">
  <img src="assets/pipeline.svg" width="100%" alt="WaveBP pipeline. An encoder produces eight tables. A frozen tabular model reads them in context. A decoder exchanges signed messages and propagates class scores.">
</p>

## One edge, two roles

Suppose two connected nodes belong to different classes. Averaging their features could erase a useful distinction. Yet if nodes of class A often connect to nodes of class B, a confident prediction of B at one endpoint can support A at the other.

<p align="center">
  <img src="assets/edge.svg" width="100%" alt="An edge connects nodes u and v. Before prediction their attributes differ. After prediction, evidence for B at v supports A at u when the two classes frequently connect.">
</p>

The encoder preserves differences that a fixed-width table might discard. The decoder can then exploit the relationship between classes without forcing adjacent nodes to agree.

## Architecture

| Component | What it learns or computes | Output |
| :--- | :--- | :--- |
| [Wave encoder](wavebp/encoder.py) | Uses labeled context to select neighborhood averages and contrasts for each input attribute. | Eight `N × 128` tables |
| [Frozen backbone](wavebp/backbone.py) | Reads each table with the same TabDPT weights. [Four-fold fusion](wavebp/inference.py) fits the view weights on held-out context rows. | First probabilities and two `N × 512` states |
| [Wave decoder](wavebp/decoder.py) | Exchanges signed messages, compares nodes with class prototypes and propagates scores using observed class relationships. | One probability distribution per node |

<details>
<summary><strong>How the eight views divide the work</strong></summary>

| Views | Resolution | Signal |
| --- | --- | --- |
| 1–4 | Fine | Node attributes, low-pass diffusion, local contrast and non-backtracking two-hop neighborhoods |
| 5–7 | Coarse | Aligned low-frequency and node-level features with entropy-based rank selection |
| 8 | Structural | Local graph geometry and variations in the leading feature directions |

The original feature count can change across graphs. Each view still has 128 columns. The decoder builds a new set of prototypes from context labels for each graph, so the output dimension follows the task.

</details>

<details>
<summary><strong>Which parameters change on a new graph?</strong></summary>

| Mode | Encoder · 204,766 | Backbone · 63,040,528 | Decoder · 10,764,978 |
| --- | --- | --- | --- |
| Frozen inference | Fixed | Fixed | Fixed |
| Decoder adaptation | Fixed | Fixed | Updated on a fresh copy |

Both modes fit eight mixture weights from context labels. One pass includes the out-of-fold reads needed for fusion. Predictions never feed back into the encoder. The decoder uses a single learned mixing coefficient and has no separate task-specific linear head.

</details>

## Quick start

Install in a Python 3.11 environment. For GPU inference, install a [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA environment.

```bash
python -m pip install -r requirements.txt
python -m wavebp --smoke
```

The CPU check runs the full architecture with randomly initialized parameters on a 48-node graph. It checks output shape, normalization and the eight view weights. It needs no downloads after installation and does not measure accuracy.

```text
WaveBP CPU check passed | 48 nodes | 8 views | 3 classes | random weights
```

## Predict on a graph

This repository contains **the main model implementation only**. Pretrained weights and graph files are external inputs. To run learned predictions, place the three compatible checkpoints in one directory.

| Checkpoint | What the loader reads |
| --- | --- |
| `dualwfv3_8_sh.pt` | Eight-view encoder weights and Shannon rank mode |
| `flagship_cpt_tabdpt.pt` | Graph-pretrained TabDPT parameters and configuration |
| `wavebp_sl_scale_l.pt` | Wave decoder configuration and pretrained parameters |

All three state dictionaries are loaded strictly. A generic TabDPT checkpoint may have a different configuration.

### Python

```python
import torch
from wavebp import WaveBP

graph = torch.load("data/Cora.pt", map_location="cpu", weights_only=True)
split = graph["splits"][0]
model = WaveBP.from_pretrained("checkpoints", device="cuda")

result = model.predict(
    graph["x"], graph["edge_index"], graph["y"],
    split["train_mask"], num_classes=7,
)
query = ~split["train_mask"].to(result["prediction"].device)
classes = result["prediction"][query].argmax(dim=-1)
print(classes[:10].tolist())
```

### Command line

For a graph with seven classes, the first command freezes all network weights. The second adapts a fresh copy of the decoder for up to 420 epochs and selects by validation performance.

```bash
python -m wavebp --checkpoints checkpoints --graph data/Cora.pt --classes 7 --split 0 --out frozen.pt
python -m wavebp --checkpoints checkpoints --graph data/Cora.pt --classes 7 --split 0 --epochs 420 --out adapted.pt
```

Use `--device cpu` for small inputs. For binary tasks evaluated by ROC-AUC, set `--classes 2 --binary-auc`. Set the class count from the task vocabulary. The CLI uses seed `42 + split` and reads the supplied split without resampling it.

<details>
<summary><strong>Input and output contract</strong></summary>

A graph is a PyTorch dictionary. Use dense features, zero-based node indices and contiguous class IDs.

| Field | Shape | Meaning |
| --- | --- | --- |
| `x` | `[N, F]` | Floating-point node attributes |
| `edge_index` | `[2, E]` | Int64 source and destination indices |
| `y` | `[N]` | Integer class IDs. Unknown labels may be `-1`. |
| `splits[i]["train_mask"]` | `[N]` | Boolean context mask |
| `splits[i]["val_mask"]` | `[N]` | Disjoint Boolean validation mask for adaptation |

The encoder sees context labels only. The adaptation loop also uses validation labels to select an epoch. The prediction API never takes a test mask. Keep evaluation separate and score only the intended held-out rows.

The returned dictionary contains `first_pass`, `frozen` and `prediction` (each `[N, C]`), plus `view_weights` and the selected `epoch`. A selected epoch of zero keeps the frozen decoder. The command line writes these tensors to CPU when given a new output path.
</details>

## Inside the model

| Start here | Follow the computation |
| --- | --- |
| [Model API](wavebp/model.py) | Load weights, separate context from queries and select the inference mode |
| [Graph operations](wavebp/graph.py) | Sparse propagation, wave blocks and graph geometry |
| [Encoding](wavebp/encoder.py) | Build the multiresolution signal bank and assemble tables |
| [Tabular inference](wavebp/backbone.py) | Read context rows and group classes above the backbone limit |
| [View fusion](wavebp/inference.py) | Estimate out-of-fold weights and combine node states |
| [Decoding](wavebp/decoder.py) | Estimate compatibility, propagate evidence and fuse scores |
| [Adaptation](wavebp/adaptation.py) | Train on context episodes and select an exponential moving average using validation labels |

Verified locally with Python 3.11, PyTorch 2.11 and NumPy 1.26. GPU sparse reductions and attention kernels can produce different floating-point results across runs.
