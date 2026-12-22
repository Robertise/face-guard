"""The liveness network, its checkpoint loader, and the ONNX export check."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from faceguard.liveness import INPUT_SIZE, preprocess  # noqa: E402
from faceguard.models import export as export_module  # noqa: E402
from faceguard.models.liveness import LivenessNet, load_checkpoint  # noqa: E402
from faceguard.stages.liveness import OnnxPredictor, softmax  # noqa: E402


def _random_net(seed: int = 0) -> LivenessNet:
    """A network with random weights whose output really depends on the input.

    A freshly initialised MobileNet passes almost no signal through in eval mode (every input
    gives the same logits), which would make the comparisons below meaningless. Running a few
    batches in training mode first sets the batch-norm statistics so the signal survives.
    """
    torch.manual_seed(seed)
    net = LivenessNet()
    for module in net.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.momentum = None  # plain average over the calibration batches
    net.train()
    with torch.no_grad():
        for _ in range(3):
            net(torch.rand(32, 3, INPUT_SIZE, INPUT_SIZE) * 2 - 1)
        net.head[5].weight.mul_(3.0)  # spread the two logits so decisions are not all ties
    return net.eval()


@pytest.fixture(scope="module")
def net() -> LivenessNet:
    return _random_net()


def test_output_is_one_pair_of_logits_per_image(net: LivenessNet) -> None:
    out = net(torch.zeros(3, 3, INPUT_SIZE, INPUT_SIZE))
    assert out.shape == (3, 2)


def test_input_normalisation_is_inside_the_network(net: LivenessNet) -> None:
    """Pixel value -1 (black) and +1 (white) must give different outputs: nothing is bypassed."""
    x = torch.rand(2, 3, INPUT_SIZE, INPUT_SIZE) * 2 - 1
    plain = net(x)
    net.mean.add_(0.1)  # a different normalisation must change the answer
    try:
        assert not torch.allclose(plain, net(x))
    finally:
        net.mean.sub_(0.1)
    assert not torch.allclose(net(x[:1]), net(-x[:1]))


def test_checkpoint_with_prefix_and_extra_branch_loads(tmp_path, net: LivenessNet) -> None:
    state = {f"module.{k}": v for k, v in net.state_dict().items()}
    state["module.FTGenerator.conv.weight"] = torch.zeros(1)  # training-only branch
    path = tmp_path / "ckpt.pth"
    torch.save(state, path)
    loaded = load_checkpoint(path)
    x = torch.randn(2, 3, INPUT_SIZE, INPUT_SIZE)
    assert torch.allclose(loaded(x), net(x), atol=1e-6)
    assert not loaded.training


def test_checkpoint_missing_a_weight_is_rejected(tmp_path, net: LivenessNet) -> None:
    state = dict(net.state_dict())
    state.pop("head.5.weight")
    path = tmp_path / "ckpt.pth"
    torch.save(state, path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path)


def test_exported_onnx_matches_pytorch(tmp_path, net: LivenessNet) -> None:
    path = tmp_path / "liveness.onnx"
    export_module.export_onnx(net, path)
    report = export_module.verify(net, path, export_module.synthetic_crops(25), 0.1678)
    assert report.max_logit_diff < export_module.TOLERANCE
    assert report.decisions_agree


def test_onnx_accepts_a_batch_of_any_size(tmp_path, net: LivenessNet) -> None:
    path = tmp_path / "liveness.onnx"
    export_module.export_onnx(net, path)
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = session.run(None, {"input": np.zeros((4, 3, INPUT_SIZE, INPUT_SIZE), np.float32)})[0]
    assert out.shape == (4, 2)


def test_export_liveness_writes_file_and_provenance(tmp_path, net: LivenessNet) -> None:
    ckpt = tmp_path / "ckpt.pth"
    torch.save(net.state_dict(), ckpt)
    out = tmp_path / "models" / "liveness.onnx"
    report = export_module.export_liveness(ckpt, out, export_module.synthetic_crops(10))
    assert out.is_file()
    provenance = out.with_suffix(".onnx.json").read_text()
    assert '"checkpoint_sha256"' in provenance and '"max_logit_diff"' in provenance
    assert report.inputs_checked == 10


def test_bad_export_is_deleted(tmp_path, net: LivenessNet, monkeypatch) -> None:
    """If the ONNX answers drift beyond the tolerance, no file is left to be used by accident."""
    ckpt = tmp_path / "ckpt.pth"
    torch.save(net.state_dict(), ckpt)
    out = tmp_path / "liveness.onnx"
    monkeypatch.setattr(export_module, "TOLERANCE", -1.0)  # nothing can be that close
    with pytest.raises(RuntimeError, match="differs"):
        export_module.export_liveness(ckpt, out, export_module.synthetic_crops(3))
    assert not out.exists()


def test_stage_predictor_gives_the_torch_probability(tmp_path, net: LivenessNet) -> None:
    path = tmp_path / "liveness.onnx"
    export_module.export_onnx(net, path)
    crop = export_module.synthetic_crops(1, seed=5)[0]
    batch = preprocess(crop)
    p_onnx = softmax(OnnxPredictor(path, threads=1)(batch))[0]
    with torch.no_grad():
        p_torch = torch.softmax(net(torch.from_numpy(batch)), dim=1)[0, 0].item()
    assert 0.0 <= p_onnx <= 1.0
    assert abs(p_onnx - p_torch) < 1e-5
