# OAFES MNIST Example

This example demonstrates training OAFES on MNIST digit classification.

## Usage

```bash
cd OAFES

# Basic training
python -m oafes.examples.mnist_example --epochs 10 --batch-size 64

# Custom configuration
python -m oafes.examples.mnist_example --epochs 20 --batch-size 128 --lr 0.001 --device cuda

# With specific parameters
python -m oafes.examples.mnist_example --field-channels 16 --feature-channels 32 --num-tokens 128
```

## Expected Output

After 10 epochs, expect approximately:
- Training accuracy: >98%
- Test accuracy: >98%
- Training time: ~5-10 minutes on CPU

## Configuration Options

| Argument | Default | Description |
|----------|---------|-------------|
| --epochs | 10 | Number of training epochs |
| --batch-size | 64 | Batch size |
| --lr | 0.001 | Learning rate |
| --weight-decay | 1e-4 | Weight decay |
| --field-channels | 8 | Channels for geometry/color/potential fields |
| --feature-channels | 16 | Channels for feature field |
| --num-tokens | 64 | Number of output tokens |
| --llm-hidden-dim | 256 | LLM hidden dimension |
| --use-resonance | True | Use field resonance |

## Output Files

After training, the following files will be created in `./checkpoints/`:
- `best_model.pth` - Best model checkpoint
- `field_evolution.png` - Field visualization

## Training Process

1. **Field Initialization**: Input image is encoded into four fields (geometry, color, feature, potential)
2. **Micro-scale Evolution** (6 steps): Local reaction, high-frequency detail preservation
3. **Resonance**: Cross-modal field enhancement
4. **Meso-scale Evolution** (10 steps): Structural diffusion, increasing coupling
5. **Resonance**: Second resonance pass
6. **Macro-scale Evolution** (8 steps): Global structure, strong coupling
7. **Semantic Collapse**: Aggregation and token generation
8. **Classification**: Final digit prediction

## Troubleshooting

### Out of Memory
Reduce batch size or field channels:
```bash
python -m oafes.examples.mnist_example --batch-size 32 --field-channels 4
```

### Slow Training
Use GPU if available:
```bash
python -m oafes.examples.mnist_example --device cuda
```

### NaN Loss
Reduce learning rate:
```bash
python -m oafes.examples.mnist_example --lr 0.0005
```
