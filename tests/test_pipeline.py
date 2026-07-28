"""End-to-end pipeline tests for OAFES."""

import pytest
import torch

from oafes.pipeline import OAFESPipeline
from oafes.core.collapse.semantic_collapse import ClassificationHead


class TestOAFESPipeline:
    def test_pipeline_initialization(self):
        model = OAFESPipeline(
            in_channels=1,
            num_classes=10,
            field_channels=8,
            feature_channels=16,
        )
        assert model is not None

    def test_forward_shape(self):
        model = OAFESPipeline(
            in_channels=1,
            num_classes=10,
            field_channels=8,
            feature_channels=16,
            num_tokens=64,
            llm_hidden_dim=256,
        )
        model.eval()
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x)
        assert "logits" in output
        assert output["logits"].shape == (2, 10)

    def test_forward_with_fields(self):
        model = OAFESPipeline(
            in_channels=1,
            num_classes=10,
            field_channels=8,
            feature_channels=16,
        )
        model.eval()
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x, return_fields=True)
        assert "logits" in output
        assert "fields" in output
        assert len(output["fields"]) == 4

    def test_forward_with_tokens(self):
        model = OAFESPipeline(
            in_channels=1,
            num_classes=10,
            field_channels=8,
            feature_channels=16,
            num_tokens=64,
            llm_hidden_dim=256,
        )
        model.eval()
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x, return_tokens=True)
        assert "logits" in output
        assert "tokens" in output
        assert output["tokens"].shape[0] == 2
        assert output["tokens"].shape[-1] == 256

    def test_gradient_flow(self):
        model = OAFESPipeline(
            in_channels=1,
            num_classes=10,
            field_channels=8,
            feature_channels=16,
        )
        x = torch.randn(2, 1, 28, 28)
        labels = torch.tensor([3, 7])
        
        output = model(x)
        logits = output["logits"]
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_no_nan_outputs(self):
        model = OAFESPipeline(
            in_channels=1,
            num_classes=10,
            field_channels=8,
            feature_channels=16,
        )
        model.eval()
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x)
        assert not torch.isnan(output["logits"]).any()
        assert not torch.isinf(output["logits"]).any()


class TestClassificationHead:
    def test_classification_shape(self):
        head = ClassificationHead(input_dim=256, num_classes=10)
        tokens = torch.randn(2, 64, 256)
        with torch.no_grad():
            output = head(tokens)
        assert output.shape == (2, 10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
