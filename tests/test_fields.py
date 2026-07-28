"""Unit tests for OAFES field modules."""

import pytest
import torch

from oafes.core.fields.geometry_field import GeometryField
from oafes.core.fields.color_field import ColorField
from oafes.core.fields.feature_field import FeatureField
from oafes.core.fields.potential_field import PotentialField


class TestGeometryField:
    def test_initialization(self):
        model = GeometryField(in_channels=1, field_channels=8)
        assert model.field_channels == 8
        assert model.in_channels == 1

    def test_forward_shape(self):
        model = GeometryField(in_channels=1, field_channels=8)
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 8, 28, 28)

    def test_gradient_flow(self):
        model = GeometryField(in_channels=1, field_channels=8)
        x = torch.randn(2, 1, 28, 28, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None


class TestColorField:
    def test_initialization(self):
        model = ColorField(in_channels=1, field_channels=8)
        assert model.field_channels == 8

    def test_forward_shape(self):
        model = ColorField(in_channels=1, field_channels=8)
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 8, 28, 28)


class TestFeatureField:
    def test_initialization(self):
        model = FeatureField(in_channels=1, field_channels=16)
        assert model.field_channels == 16

    def test_forward_shape(self):
        model = FeatureField(in_channels=1, field_channels=16)
        x = torch.randn(2, 1, 28, 28)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 16, 28, 28)


class TestPotentialField:
    def test_initialization(self):
        model = PotentialField(field_channels=8)
        assert model.field_channels == 8

    def test_forward_shape(self):
        model = PotentialField(field_channels=8)
        output = model(batch_size=2, height=28, width=28)
        assert output.shape == (2, 8, 28, 28)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
