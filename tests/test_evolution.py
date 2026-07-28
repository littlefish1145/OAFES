"""Unit tests for OAFES evolution modules."""

import pytest
import torch

from oafes.core.evolution.diffusion import DiffusionOperator, compute_laplacian
from oafes.core.evolution.reaction import ReactionOperator
from oafes.core.evolution.coupling import FieldCoupling


class TestDiffusion:
    def test_laplacian_shape(self):
        field = torch.randn(2, 8, 28, 28)
        lap = compute_laplacian(field)
        assert lap.shape == field.shape

    def test_diffusion_operator_shape(self):
        op = DiffusionOperator(base_diffusion_coef=0.1)
        field = torch.randn(2, 8, 28, 28)
        with torch.no_grad():
            output = op(field)
        assert output.shape == field.shape

    def test_diffusion_stability(self):
        op = DiffusionOperator(base_diffusion_coef=0.1)
        field = torch.randn(2, 8, 28, 28)
        with torch.no_grad():
            output = op(field)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestReaction:
    def test_reaction_operator_shape(self):
        op = ReactionOperator(base_reaction_rate=0.5)
        field = torch.randn(2, 8, 28, 28)
        with torch.no_grad():
            output = op(field)
        assert output.shape == field.shape

    def test_reaction_nonlinearity(self):
        op = ReactionOperator(base_reaction_rate=0.5)
        field = torch.randn(2, 8, 28, 28)
        nonlinearity = op.allen_cahn_nonlinearity(field)
        assert nonlinearity.shape == field.shape
        assert (nonlinearity <= 1.0).all()


class TestCoupling:
    def test_coupling_shape(self):
        op = FieldCoupling(
            field_i_channels=8,
            field_j_channels=8,
            coupling_strength=0.1,
        )
        field_i = torch.randn(2, 8, 28, 28)
        field_j = torch.randn(2, 8, 28, 28)
        with torch.no_grad():
            output = op(field_i, field_j)
        assert output.shape == field_i.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
