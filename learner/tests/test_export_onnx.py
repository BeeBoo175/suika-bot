import torch

from suika_learner.expert_data import ObservationLayout
from suika_learner.export_onnx import export_model
from suika_learner.model import NetworkConfig, PolicyValueNet, save_network

LAYOUT = ObservationLayout(
    observation_size=199, max_fruits=64, fruit_fields=3, bag_types=5, columns=32
)


def test_pairwise_column_attn_exports_to_single_onnx_with_exact_parity(tmp_path):
    torch.manual_seed(0)
    config = NetworkConfig(
        width=32,
        layers=2,
        heads=4,
        hidden=64,
        pairwise=True,
        edge_values=True,
        column_attn=True,
        queue_in_encoder=True,
    )
    network = PolicyValueNet(LAYOUT, config).eval()
    pt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    save_network(network, pt_path)

    report = export_model(pt_path, onnx_path)
    assert onnx_path.exists()
    assert not (tmp_path / "model.onnx.data").exists()
    assert report["maxLogitErr"] < 1e-4
    assert report["maxValueErr"] < 1e-4
