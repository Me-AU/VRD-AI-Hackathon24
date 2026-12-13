"""Exercise the action loader on invented clips, with no downloaded data or weights."""
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

# The original loader imports its sibling grid_sampler as a top-level module.
sys.path.insert(0, str(Path(__file__).resolve().parent / "dataloader"))
from action_dataloader import BatchGenerator


def example(folder, length_b, warp, mismatch=False):
    labels = {"Place": 0, "Turn": 1}
    lengths = {"A": 3, "B": length_b}
    for name, length in lengths.items():
        y = ["Place", "Turn", "Turn"][:length]
        if mismatch and name == "A":
            y.pop()
        (folder / f"{name}.txt").write_text("\n".join(y) + "\n", encoding="ascii")
        x = np.linspace(0, 1, num=2048 * length, dtype=np.float32)
        np.save(folder / f"{name}.npy", x.reshape(2048, length))

    loader = BatchGenerator(2, labels, str(folder), str(folder), 1,
                            "asformer" if warp else "mstcn")
    loader.load_examples()
    x, targets, mask, names = loader.next_batch(2, if_warp=warp)
    assert x.shape == (2, 2048, 3) and torch.isfinite(x).all()
    assert targets.shape == (2, 3) and mask.shape == (2, 2, 3)
    for i, name in enumerate(names):
        n = lengths[name]
        assert mask[i].tolist() == [[1] * n + [0] * (3 - n)] * 2
        assert ((targets[i, :n] == 0) | (targets[i, :n] == 1)).all()
        assert (targets[i, n:] == -100).all()
        assert (x[i, :, n:] == 0).all()
        if not warp:
            assert targets[i, :n].tolist() == [0, 1, 1][:n]
    print(f"PASS warp={warp}, B length={length_b}, B targets={targets[names.index('B')].tolist()}")
    return x, targets


def main():
    torch.manual_seed(11)
    random.seed(11)
    np.random.seed(11)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for warp in (False, True):
            example(folder, 3, warp)
            x, y = example(folder, 2, warp)
            if not warp:
                # A tiny CPU-only gradient check, separate from the original notebook.
                model = torch.nn.Conv1d(2048, 2, 1)
                before = model.weight.detach().clone()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                loss = torch.nn.functional.cross_entropy(model(x), y, ignore_index=-100)
                loss.backward()
                optimizer.step()
                assert torch.isfinite(loss) and not torch.equal(before, model.weight)
                print("PASS one gradient step with ignored padding")
        # Both clips now have two labels, while A still has three feature frames.
        try:
            example(folder, 2, False, mismatch=True)
        except RuntimeError as error:
            if "size" not in str(error).lower():
                raise
            print("PASS reproduced the historical feature/label size error")
        else:
            raise AssertionError("Expected an incompatible batch to fail")


if __name__ == "__main__":
    main()
