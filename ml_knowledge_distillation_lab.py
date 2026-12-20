"""
Knowledge Distillation Lab.

Implements Hinton-style knowledge distillation from scratch with the
standard library only: a large teacher MLP is trained on a synthetic
3-class problem, then a small student MLP is trained three ways --
alone on hard labels, and distilled with a temperature-softened
mixture of soft (teacher) and hard (true label) losses -- so the
accuracy and parameter-count trade-off can be compared directly.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = list[float]
Dataset = list[tuple[Vector, int]]


def make_dataset(n: int, rng: random.Random, noise: float = 0.55) -> Dataset:
    """Three Gaussian blobs in 2-D, labels 0/1/2, overlapping enough
    that soft probabilities carry useful 'dark knowledge'."""
    centres = [(1.6, 0.0), (-0.8, 1.4), (-0.8, -1.4)]
    data: Dataset = []
    for i in range(n):
        label = i % 3
        cx, cy = centres[label]
        data.append(([cx + noise * rng.gauss(0, 1),
                      cy + noise * rng.gauss(0, 1)], label))
    rng.shuffle(data)
    return data


def softmax(logits: Vector, temperature: float = 1.0) -> Vector:
    """Temperature-scaled softmax: p_i ~ exp(z_i / T)."""
    scaled = [z / temperature for z in logits]
    peak = max(scaled)
    exps = [math.exp(z - peak) for z in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def cross_entropy(probs: Vector, label: int) -> float:
    return -math.log(max(probs[label], 1e-12))


def soft_cross_entropy(student_probs: Vector, teacher_probs: Vector) -> float:
    """Cross-entropy between two distributions (soft targets)."""
    return -sum(t * math.log(max(s, 1e-12))
                for s, t in zip(student_probs, teacher_probs))


class MLP:
    """One-hidden-layer MLP classifier with tanh hidden units.

    Weights are plain nested lists; forward/backward are hand-written
    so every gradient in the distillation loss is visible.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 rng: random.Random) -> None:
        scale1 = math.sqrt(2.0 / input_dim)
        scale2 = math.sqrt(2.0 / hidden_dim)
        self.w1 = [[rng.gauss(0, scale1) for _ in range(input_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.w2 = [[rng.gauss(0, scale2) for _ in range(hidden_dim)]
                   for _ in range(output_dim)]
        self.b2 = [0.0] * output_dim
        self.hidden_dim = hidden_dim

    def parameter_count(self) -> int:
        return (sum(len(r) for r in self.w1) + len(self.b1)
                + sum(len(r) for r in self.w2) + len(self.b2))

    def forward(self, x: Vector) -> tuple[Vector, Vector]:
        """Return (hidden activations, output logits)."""
        hidden = [math.tanh(sum(self.w1[h][i] * x[i] for i in range(len(x)))
                            + self.b1[h]) for h in range(self.hidden_dim)]
        logits = [sum(self.w2[o][h] * hidden[h]
                      for h in range(self.hidden_dim)) + self.b2[o]
                  for o in range(len(self.b2))]
        return hidden, logits

    def predict(self, x: Vector) -> int:
        _, logits = self.forward(x)
        return max(range(len(logits)), key=lambda i: logits[i])

    def accuracy(self, data: Dataset) -> float:
        correct = sum(1 for x, y in data if self.predict(x) == y)
        return correct / max(len(data), 1)

    def backward_step(self, x: Vector, grad_logits: Vector, lr: float) -> None:
        """Backpropagate dLoss/dlogits and apply one SGD update."""
        hidden, _ = self.forward(x)
        grad_hidden = [0.0] * self.hidden_dim
        for o, g in enumerate(grad_logits):
            for h in range(self.hidden_dim):
                grad_hidden[h] += g * self.w2[o][h]
                self.w2[o][h] -= lr * g * hidden[h]
            self.b2[o] -= lr * g
        for h in range(self.hidden_dim):
            delta = grad_hidden[h] * (1.0 - hidden[h] ** 2)  # tanh'
            for i in range(len(x)):
                self.w1[h][i] -= lr * delta * x[i]
            self.b1[h] -= lr * delta


def train_hard(model: MLP, data: Dataset, rng: random.Random,
               epochs: int, lr: float) -> list[float]:
    """Standard training on one-hot hard labels."""
    losses: list[float] = []
    for _ in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        total = 0.0
        for idx in order:
            x, y = data[idx]
            _, logits = model.forward(x)
            probs = softmax(logits)
            total += cross_entropy(probs, y)
            grad = probs[:]
            grad[y] -= 1.0  # d(CE)/dlogits = p - one_hot(y)
            model.backward_step(x, grad, lr)
        losses.append(total / len(data))
    return losses


@dataclass
class DistillConfig:
    temperature: float = 3.0
    alpha: float = 0.7  # weight on the soft loss; 1-alpha on hard loss


def train_distilled(student: MLP, teacher: MLP, data: Dataset,
                    rng: random.Random, epochs: int, lr: float,
                    config: DistillConfig) -> list[float]:
    """Distillation loss: alpha * T^2 * CE_soft + (1-alpha) * CE_hard.

    The T^2 factor (Hinton et al.) keeps the soft-gradient magnitude
    roughly independent of temperature. Gradient w.r.t. student logits
    is alpha * T * (p_student^T - p_teacher^T) + (1-alpha) * (p - y).
    """
    temp = config.temperature
    losses: list[float] = []
    for _ in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        total = 0.0
        for idx in order:
            x, y = data[idx]
            _, teacher_logits = teacher.forward(x)
            _, student_logits = student.forward(x)
            teacher_soft = softmax(teacher_logits, temp)
            student_soft = softmax(student_logits, temp)
            student_hard = softmax(student_logits)
            soft_loss = soft_cross_entropy(student_soft, teacher_soft)
            hard_loss = cross_entropy(student_hard, y)
            total += (config.alpha * temp * temp * soft_loss
                      + (1.0 - config.alpha) * hard_loss)
            grad = [
                config.alpha * temp * (student_soft[o] - teacher_soft[o])
                + (1.0 - config.alpha) * (student_hard[o] - (1.0 if o == y else 0.0))
                for o in range(len(student_logits))
            ]
            student.backward_step(x, grad, lr)
        losses.append(total / len(data))
    return losses


def show_soft_targets(teacher: MLP, data: Dataset) -> None:
    """Print how temperature reveals class similarities."""
    print("Teacher soft targets for 3 example points (dark knowledge):")
    shown: set[int] = set()
    for x, y in data:
        if y in shown:
            continue
        shown.add(y)
        _, logits = teacher.forward(x)
        hard = softmax(logits, 1.0)
        soft = softmax(logits, 3.0)
        fmt = lambda p: "[" + ", ".join(f"{v:.3f}" for v in p) + "]"
        print(f"  true class {y}: T=1 {fmt(hard)}   T=3 {fmt(soft)}")
        if len(shown) == 3:
            break


def main() -> None:
    rng = random.Random(42)
    train = make_dataset(600, rng)
    test = make_dataset(300, rng)

    print("=== Knowledge Distillation Lab ===")
    print(f"Data: {len(train)} train / {len(test)} test, 3 classes, 2-D blobs")
    print()

    teacher = MLP(input_dim=2, hidden_dim=32, output_dim=3, rng=rng)
    print(f"Teacher MLP: hidden=32, parameters={teacher.parameter_count()}")
    losses = train_hard(teacher, train, rng, epochs=40, lr=0.08)
    print(f"  teacher train loss: epoch 1 = {losses[0]:.4f}, "
          f"epoch 40 = {losses[-1]:.4f}")
    print(f"  teacher accuracy: train {teacher.accuracy(train):.3f}, "
          f"test {teacher.accuracy(test):.3f}")
    print()
    show_soft_targets(teacher, train)
    print()

    student_alone = MLP(input_dim=2, hidden_dim=4, output_dim=3, rng=random.Random(1))
    print(f"Student MLP: hidden=4, parameters={student_alone.parameter_count()} "
          f"({teacher.parameter_count() / student_alone.parameter_count():.1f}x smaller)")
    train_hard(student_alone, train, rng, epochs=40, lr=0.08)
    print(f"  student alone (hard labels): test accuracy "
          f"{student_alone.accuracy(test):.3f}")

    for temp in (1.0, 2.0, 3.0, 5.0):
        student = MLP(input_dim=2, hidden_dim=4, output_dim=3,
                      rng=random.Random(1))
        config = DistillConfig(temperature=temp, alpha=0.7)
        dlosses = train_distilled(student, teacher, train, rng,
                                  epochs=40, lr=0.08, config=config)
        print(f"  student distilled T={temp:.0f}, alpha=0.7: "
              f"test accuracy {student.accuracy(test):.3f}, "
              f"final loss {dlosses[-1]:.4f}")

    print()
    print("Takeaway: the distilled student learns from the teacher's full")
    print("probability distribution, not just the single correct label,")
    print("so a much smaller network keeps most of the teacher's accuracy.")


if __name__ == "__main__":
    main()
