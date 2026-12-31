"""Saves the trained network for use without PyTorch.   python training/export.py .cache/wide.pt wide"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bite_size.whole import NETS  # noqa: E402
from training.train import LeafNet  # noqa: E402

if __name__ == "__main__":
    net = LeafNet()
    net.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    net.eval()
    n = NETS[sys.argv[2]][0]
    out = str(Path(__file__).resolve().parent.parent / f"bite_size/{sys.argv[2]}.onnx")
    x = torch.rand(2, 1, n, n)
    torch.onnx.export(net, x, out, input_names=["left"], output_names=["whole"], dynamic_axes={"left": {0: "n"}, "whole": {0: "n"}}, opset_version=17, dynamo=False)
    a, b = net(x).detach().numpy(), ort.InferenceSession(out).run(None, {"left": x.numpy()})[0]
    print("largest difference", np.abs(a - b).max(), "size", Path(out).stat().st_size)
