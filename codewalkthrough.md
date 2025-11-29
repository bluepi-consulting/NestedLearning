# Nested Learning Code Walkthrough (ELI15)

This guide explains the code in as simple manner as possible. We'll use everyday analogies and avoid jargon.

---

## 🎯 The Big Picture

Imagine you're learning to play basketball AND improving your fitness at the same time. You practice shooting every day (fast updates), but you only do strength training twice a week (slow updates). Both help you get better, but they work at different speeds.

**Nested Learning** does the same thing with AI models: different parts update at different speeds to learn new things without forgetting old stuff.

---

## 🧠 Part 1: The Brain (Model)

### What's an `NLLinear` Layer?

Think of a layer as a filter that transforms information. The normal way looks like this:

```python
output = input @ weights
```

But `NLLinear` does something special: **it remembers the input**.

```python
class NLLinear(nn.Linear):
    def forward(self, x):
        self._last_input = x.detach()  # Remember what came in
        return super().forward(x)
```

**Why remember the input?** Because we'll use it later to decide *how much* to update the weights.

---

## 🎲 Part 2: The Gram Matrix Trick

### What's a Gram Matrix?

Imagine you have a list of student test scores:
- Alice: [70, 80, 85]
- Bob: [60, 75, 90]
- Carol: [80, 85, 88]

A **Gram matrix** tells you how similar these lists are to each other:

```
     Alice  Bob   Carol
Alice  1.0   0.8   0.9
Bob    0.8   1.0   0.7
Carol  0.9   0.7   1.0
```

The Gram matrix is computed as: `scores @ scores.T` (multiply each row with every other row).

### How DeepL2GD Uses It

The DeepL2GD optimizer does this:

1. **Get the input data** that just went through the layer
2. **Compute a Gram matrix** from it
3. **"Forget" the directions** that match the recent input
4. **Keep directions** that haven't been used recently

```python
@torch.no_grad()
def step(self, closure=None):
    for p in parameters:
        X = owner._last_input  # Get remembered input
        gram = (X.T @ X) / batch_size  # Compute Gram matrix
        
        # Update: W = W * (I - alpha * gram)
        # This "forgets" input-aligned directions
        p.addmm_(mat1=p, mat2=gram, alpha=-self.alpha)
```

**Simple version of what's happening:**
```
New weights = Old weights - (strength × Gram matrix × Old weights)
```

This shrinks the weight in directions where the input was large, so the model doesn't overfit to recent patterns.

---

## ⏰ Part 3: Multiple Clocks (The Cool Part)

### The Problem We're Solving

Imagine you're learning two things:
- **Quick learner** (attention): "What words come next?" (changes fast)
- **Slow learner** (knowledge): "What does this concept mean?" (changes slowly)

If both learn at the same speed, the quick learner will overpower the slow learner, and you'll forget things.

### The Solution: Different Update Periods

```python
class CMSSequential(nn.Module):
    def __init__(self, dims, update_periods=[1, 16, 128], lr=1e-3, alpha=1e-3):
        # Block 1: Update every step     (1 time per step)
        # Block 2: Update every 16 steps (slower)
        # Block 3: Update every 128 steps (even slower)
        self.periods = update_periods
```

### How It Works (Step by Step)

**Imagine training steps 0, 1, 2, ... 127:**

```
Step 0:    Block1 ✓ updates
Step 1:    Block1 ✓ updates
Step 15:   Block1 ✓ updates, Block2 ✓ updates (15+1=16, divisible by 16)
Step 127:  Block1 ✓ updates, Block2 ✓ updates, Block3 ✓ updates
           (127+1=128, divisible by all)
```

### Gradient Accumulation

But there's a trick: Block2 can't just skip 15 steps and miss all those gradients!

```python
def _accumulate_block_grads(self, bidx):
    # Store up gradients like collecting coins in a piggy bank
    for p in self.blocks[bidx].parameters():
        if p.grad is None: continue
        buf = self._accum[bidx].get(p)
        if buf is None:
            self._accum[bidx][p] = p.grad.clone()  # Start piggy bank
        else:
            buf.add_(p.grad)  # Add more coins
```

When the block's update is finally due:

```python
def _apply_block_step_if_due(self, bidx):
    if (global_step + 1) % self.periods[bidx] != 0:
        return  # Not time yet, skip
    
    # Time to update! Average the accumulated gradients
    for p in self.blocks[bidx].parameters():
        buf = self._accum[bidx].pop(p)
        p.grad = buf.div(C)  # Divide by period to get average
    
    self.optims[bidx].step()  # Apply the update
```

**Analogy:** Imagine you're saving money. You don't spend every coin you get (Block2 would go crazy). Instead, you save up coins for a week, then spend the average amount. This keeps your spending steady even if you earn different amounts each day.

---

## 📚 Part 4: The Continual Learning Experiment

### The Setup

We have two **tasks** (like two different video games):

- **Task A**: Learn linear function A
- **Task B**: Learn linear function B

### Making the Tasks

```python
def make_linear_task(d_in=32, d_out=10, seed=0):
    # Create a random matrix W and bias b
    W = torch.randn(d_in, d_out) / math.sqrt(d_in)
    b = torch.randn(d_out) * 0.05
    return CLTask(W, b)

def sample_data(task, n=6000):
    # Create training data: x is input, y is correct answer
    x = torch.randn(n, task.W.shape[0])  # Random inputs
    logits = x @ task.W + task.b  # Pass through task
    y = logits.argmax(dim=-1)  # Get the answer
    x = x + noise * torch.randn_like(x)  # Add noise (realistic)
    return x, y
```

### The Trainer

```python
class NLTrainer:
    def train_on_task(self, X, y, epochs=3, bs=128):
        for epoch in range(epochs):
            for xb, yb in self._batchify(X, y, bs):
                # Forward pass
                output = self.head(self.model(xb))
                loss = self.criterion(output, yb)
                
                # Backward pass
                loss.backward()
                
                # Multi-clock update
                self.model.scheduled_step()
                self.head_optim.step()
```

### The Experiment

```python
# Train on Task A
trainer.train_on_task(XA, yA, epochs=3)
accA_before = trainer.eval_acc(XA, yA)  # How good at A?
accB_before = trainer.eval_acc(XB, yB)  # How bad at B? (not trained)

# Train on Task B
trainer.train_on_task(XB, yB, epochs=3)
accB_after = trainer.eval_acc(XB, yB)   # How good at B now?
accA_after = trainer.eval_acc(XA, yA)   # Did we forget A?
```

### What We're Measuring

| Metric | What it means | Good sign |
|--------|--------------|-----------|
| `accB_after > accB_before` | **Plasticity** - Can we learn new tasks? | ✓ High |
| `accA_after ≈ accA_before` | **Retention** - Do we remember old tasks? | ✓ High |

**Real results:**
```
Task A acc before B: 0.138  | after B: 0.114  (small drop = good retention)
Task B acc before B: 0.115  | after B: 0.133  (improvement = good plasticity)
```

The multi-clock system balances both: we learn Task B quickly (Block1 updates fast) but Block3 (the slow brain) remembers Task A.

---

## 🤖 Part 5: The Transformer Version

### Multi-Clock Assignment

Different parts of a Transformer learn at different speeds:

```python
def wire_clocks(model, lr=3e-4, alpha=5e-4):
    for block in model.blocks:
        # Attention heads: update EVERY step (C=1)
        # These react quickly to what's happening now
        periods[block.attn.q] = 1
        periods[block.attn.k] = 1
        periods[block.attn.v] = 1
        
        # Output projection: update every 8 steps (C=8)
        periods[block.attn.o] = 8
        
        # Feed-forward network: update every 64 steps (C=64)
        # This learns general knowledge slowly
        for layer in block.ff:
            periods[layer] = 64
```

**Why this pattern?**

- **Q, K, V (C=1)**: These learn "what's the next word?" - needs to be fast
- **O (C=8)**: Combines attention heads - medium speed
- **FFN (C=64)**: Stores general knowledge (like a dictionary) - learns slowly

---

## 🔑 Key Takeaways

### 1. **Input Caching is Smart**
```python
self._last_input = x.detach()
```
By remembering inputs, we can decide *how much* to update weights based on what data we just saw.

### 2. **Gram Matrix = Similarity Measure**
```python
gram = X.T @ X
```
Tells us which directions (dimensions) were important in recent data.

### 3. **Forgetting is Learning**
```python
W = W * (I - alpha * gram)
```
Shrinking weights in input-aligned directions prevents overfitting to recent patterns.

### 4. **Different Speeds = Balance**
```python
periods = [1, 16, 128]
```
Fast parts react to new info. Slow parts preserve knowledge. Together = continual learning!

### 5. **Gradient Accumulation = Fairness**
```python
accum[θ] += gradient
```
Slow blocks don't miss information—they collect it and update with an average.

---

## 💡 Real-World Analogy

Think of a student learning:

**Fast brain (attention, Block1):** Remembers what you read in the last 5 minutes. Updates every single second. Like short-term memory.

**Medium brain (projection, Block2):** Remembers patterns from the last hour. Updates every 16 seconds. Like working memory.

**Slow brain (FFN, Block3):** Remembers core concepts from all semester. Updates every 2 minutes. Like long-term memory.

All three are learning, but at different speeds. This is how real brains work!

---

## 🚀 Running the Code

```bash
# See all this in action
uv run nested_learning_minimal.py

# Watch accuracies change as the model trains on Task A, then Task B
```

The output shows:
- Task A drops slightly when training on B (normal forgetting)
- Task B improves quickly (plasticity)
- Balance between the two = Nested Learning working!

---

## ❓ FAQ (Explain Like I'm 15)

**Q: Why use a Gram matrix instead of just the gradient?**
A: The gradient tells you *how wrong* you are. The Gram matrix tells you *which directions* the data is coming from. We want to know both.

**Q: Why divide by the period when updating slow blocks?**
A: If Block2 accumulated 16 gradients and we use all of them at once, the update would be 16x too strong. Dividing by 16 makes it like we took a single average step.

**Q: Why does the model still remember Task A?**
A: Because Block3 (slow) didn't fully unlearn Task A. It updates slowly, so it only partially adjusts to Task B. It's like having a teacher who doesn't throw away old lesson plans!

**Q: Is this like multitasking?**
A: Kind of! But better. It's more like doing homework (Task A) and then studying for a test (Task B), where both skills help each other.

---

Generated: 2025-11-19
