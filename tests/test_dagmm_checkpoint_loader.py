import pytest
import torch

from src.model.dagmm import DaGMM
from src.model.inference import AnomalyModel


def test_checkpoint_loader_accepts_trained_state_dict_and_predicts(tmp_path):
    model = DaGMM(input_dim=360, n_gmm=2, latent_dim=3)
    model.phi.fill_(0.5)
    model.mu.zero_()
    model.cov.copy_(torch.eye(model.z_dim).repeat(2, 1, 1))
    checkpoint = tmp_path / "model.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": 360,
        "n_gmm": 2,
        "latent_dim": 3,
    }, checkpoint)

    loaded = AnomalyModel.from_checkpoint(checkpoint)
    prediction = loaded.predict(torch.zeros(2, 360).numpy())

    assert prediction["scores"].shape == (2,)
    assert prediction["labels"].shape == (2,)


def test_checkpoint_loader_reports_missing_model_keys(tmp_path):
    checkpoint = tmp_path / "bad.pth"
    torch.save({"state_dict": {"encoder.0.weight": torch.zeros(128, 360)}}, checkpoint)

    with pytest.raises(ValueError, match="missing required keys"):
        AnomalyModel.from_checkpoint(checkpoint)
