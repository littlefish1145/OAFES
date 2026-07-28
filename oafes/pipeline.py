"""
OAFES main pipeline module.
Combines all components into a unified field evolution system.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from oafes.core.fields.geometry_field import GeometryField
from oafes.core.fields.color_field import ColorField
from oafes.core.fields.feature_field import FeatureField
from oafes.core.fields.potential_field import PotentialField

from oafes.core.evolution.diffusion import DiffusionOperator
from oafes.core.evolution.reaction import ReactionOperator
from oafes.core.evolution.coupling import FieldCoupling
from oafes.core.evolution.text_driver import TextDrivingTerm

from oafes.core.hierarchy.micro_scale import MicroEvolution
from oafes.core.hierarchy.meso_scale import MesoEvolution
from oafes.core.hierarchy.macro_scale import MacroEvolution

from oafes.core.resonance.field_resonator import SelfResonator, FieldResonator

from oafes.core.collapse.semantic_collapse import SemanticCollapse, ClassificationHead


class OAFESPipeline(nn.Module):
    """
    Complete OAFES pipeline.
    
    Forward pass:
    1. Initialize four fields from input
    2. Hierarchical evolution (micro -> meso -> macro)
    3. Resonance triggering every 4 steps
    4. Semantic collapse
    5. Classification (optional)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        field_channels: int = 8,
        feature_channels: int = 16,
        num_tokens: int = 64,
        llm_hidden_dim: int = 256,
        use_resonance: bool = True,
        use_text: bool = False,
    ):
        """
        Args:
            in_channels: Input image channels
            num_classes: Number of output classes
            field_channels: Channels for geometry/color/potential fields
            feature_channels: Channels for feature field
            num_tokens: Number of output tokens
            llm_hidden_dim: LLM hidden dimension
            use_resonance: Whether to use resonance
            use_text: Whether to use text conditioning
        """
        super().__init__()
        
        self.geometry_field = GeometryField(
            in_channels=in_channels,
            field_channels=field_channels,
        )
        
        self.color_field = ColorField(
            in_channels=in_channels,
            field_channels=field_channels,
        )
        
        self.feature_field = FeatureField(
            in_channels=in_channels,
            field_channels=feature_channels,
        )
        
        self.potential_field = PotentialField(
            field_channels=field_channels,
            use_text=use_text,
        )
        
        self.micro_evolution = MicroEvolution(
            diffusion_coef=0.02,
            reaction_rate=0.8,
        )
        
        self.meso_evolution = MesoEvolution(
            diffusion_coef=0.05,
            reaction_rate=0.5,
            coupling_strength=0.15,
        )
        
        self.macro_evolution = MacroEvolution(
            diffusion_coef=0.08,
            reaction_rate=0.3,
            coupling_strength=0.25,
        )
        
        self.use_resonance = use_resonance
        if use_resonance:
            if use_text:
                self.resonator = FieldResonator(
                    feature_channels=feature_channels,
                    potential_channels=field_channels,
                )
            else:
                self.resonator = SelfResonator(
                    feature_channels=feature_channels,
                )
        else:
            self.resonator = None
        
        field_channels_for_collapse = 3 * field_channels + feature_channels
        self.semantic_collapse = SemanticCollapse(
            field_weights={
                "geometry": 0.25,
                "color": 0.2,
                "feature": 0.35,
                "potential": 0.2,
            },
            num_tokens=num_tokens,
            llm_hidden_dim=llm_hidden_dim,
            kan_input_dim=field_channels_for_collapse,
        )
        
        self.classification_head = ClassificationHead(
            input_dim=llm_hidden_dim,
            num_classes=num_classes,
            hidden_dim=128,
        )
        
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                if not m.weight.requires_grad:
                    continue
                if m.weight.dim() == 4:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                else:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def initialize_fields(
        self,
        image: torch.Tensor,
        text_embed: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Initialize four fields from input image.
        
        Args:
            image: Input image [B, C, H, W]
            text_embed: Optional text embedding
            
        Returns:
            Dict of initialized fields
        """
        B = image.shape[0]
        H, W = image.shape[2], image.shape[3]
        device = image.device
        
        fields = {
            "geometry": self.geometry_field(image),
            "color": self.color_field(image),
            "feature": self.feature_field(image),
            "potential": self.potential_field(B, H, W, text_embed, device),
        }
        
        return fields

    def evolve_fields(
        self,
        fields: Dict[str, torch.Tensor],
        text_embed: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Perform hierarchical field evolution.
        
        Args:
            fields: Initial fields
            text_embed: Optional text embedding
            
        Returns:
            Evolved fields
        """
        fields = self.micro_evolution(fields)
        
        if self.resonator is not None:
            fields = self.resonator(fields, text_embed)
        
        fields = self.meso_evolution(fields, text_embed)
        
        if self.resonator is not None:
            fields = self.resonator(fields, text_embed)
        
        fields = self.macro_evolution(fields, text_embed)
        
        if self.resonator is not None:
            fields = self.resonator(fields, text_embed)
        
        return fields

    def forward(
        self,
        image: torch.Tensor,
        text_embed: Optional[torch.Tensor] = None,
        return_fields: bool = False,
        return_tokens: bool = False,
    ) -> dict:
        """
        Complete forward pass.
        
        Args:
            image: Input image [B, C, H, W]
            text_embed: Optional text embedding
            return_fields: Whether to return evolved fields
            return_tokens: Whether to return token representation
            
        Returns:
            Dict containing:
                - logits: Classification logits [B, num_classes]
                - tokens: Token representation (if return_tokens)
                - fields: Evolved fields (if return_fields)
        """
        fields = self.initialize_fields(image, text_embed)
        
        fields = self.evolve_fields(fields, text_embed)
        
        tokens = self.semantic_collapse(fields)
        
        logits = self.classification_head(tokens)
        
        result = {"logits": logits}
        
        if return_tokens:
            result["tokens"] = tokens
            
        if return_fields:
            result["fields"] = fields
            
        return result
