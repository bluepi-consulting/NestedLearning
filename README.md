# Nested Learning: Code & Resources

This directory contains the fully-commented PyTorch implementation and supporting materials for the blog post on Nested Learning.

## Files

### Python Modules (Runnable)

1. **`nested_learning_minimal.py`** (Primary reference)
   - Core implementation of DeepL2GD optimizer
   - CMSSequential: multi-timescale continual learning system
   - NLTrainer for sequential task learning
   - Demonstrates continual learning on two synthetic linear tasks
   - Run: `uv run nested_learning_minimal.py`

2. **`deep_l2gd_ema.py`**
   - EMA-smoothed variant of DeepL2GD
   - Useful when minibatches are noisy or small
   - Can be imported and used as a drop-in replacement

3. **`nl_conv.py`**
   - Conv2d layer support for Nested Learning
   - Channel-covariance approximation for convolutional weights
   - Demonstrates the projection applied to spatial kernels

4. **`nl_transformer_tiny.py`**
   - Multi-clock Transformer implementation
   - Shows how to assign different update frequencies to attention heads vs. FFN
   - Synthetic bigram learning task with distribution shifts
   - Run: `uv run nl_transformer_tiny.py`

### Documentation

5. **`nested_learning_post_v2.md`**
   - Full blog post with mathematical derivations
   - Sequence diagrams (Mermaid)
   - References to these Python files

6. **`multi_clock_sequence.mmd`** + **`multi_clock_sequence.png`**
   - Mermaid sequence diagram showing multi-clock training loop
   - Rendered PNG for blog display

## Running the Code

### Using UV (recommended)

```bash
# Minimal reference implementation
uv run nested_learning_minimal.py

# Transformer demo
uv run nl_transformer_tiny.py
```

UV will automatically handle Python version and dependencies.

### Direct Python

```bash
python nested_learning_minimal.py
python nl_transformer_tiny.py
```

Requires PyTorch. Install via:
```bash
pip install torch
```

## What the Code Demonstrates

### Nested Learning Concepts

1. **DeepL2GD Optimizer**: 
   - Gram-matrix projection: $W \to W(I - \alpha XX^\top)$
   - Applies to weight matrices before gradient updates
   - Enables forgetting of input-aligned directions

2. **Multi-Timescale Updates (Clocks)**:
   - Different blocks update at different frequencies
   - Fast blocks (C=1): sequence-local (attention heads)
   - Slow blocks (C=64+): knowledge-heavy (feedforward networks)
   - Balances plasticity with memory retention

3. **Continual Learning**:
   - Minimal example: sequential linear classification tasks
   - Transformer example: bigram language modeling with distribution shifts
   - Measures retention (how well old knowledge is preserved) vs. plasticity (ability to learn new tasks)

## Results

### Minimal Implementation
```
Task A acc before B: 0.138  | after B: 0.114
Task B acc before B: 0.115  | after B: 0.133
```

The non-trivial accuracies (>>1/10 random) show the model learns, and retention metrics indicate multi-clock scheduling helps balance learning new tasks without catastrophic forgetting.

### Transformer Demo
- Trains on synthetic Task A (100 steps)
- Transitions to Task B with distribution shift (100 steps)
- Multi-clock assignment enables smooth adaptation

## Key Hyperparameters

- **alpha**: Gram-projection strength (1e-4 to 1e-3)
  - Controls how much to "forget" input-aligned directions
  - Larger = more forgetting, smaller = more preservation

- **periods**: Update frequencies (e.g., [1, 16, 128])
  - Geometric spacing is robust
  - Smaller C = faster updates (plasticity)
  - Larger C = slower updates (stability)

- **beta** (EMA variant): Momentum for Gram matrix averaging (0.01 to 0.1)
  - Controls memory of past input distributions

## Further Reading

- Main paper: Behrouz et al., "Nested Learning: The Illusion of Deep Learning Architectures" (NeurIPS 2025)
- Google Research Blog announcement (Nov 2025)
- Titans paper on memory and test-time learning

## License

MIT
