# Ml Knowledge Distillation Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)

Knowledge distillation from scratch: a large teacher MLP teaches a small student with temperature-softened soft plus hard losses.

## Features

- Hand-written MLP with tanh hidden units and full backpropagation
- Temperature softmax revealing the teacher's dark knowledge
- Distillation loss alpha*T^2*CE_soft + (1-alpha)*CE_hard with exact gradients
- Teacher vs student-alone vs distilled accuracy comparison
- Temperature sweep (T=1, 2, 3, 5) with parameter-count comparison

## How to run

```bash
python3 ml_knowledge_distillation_lab.py
```

## Author

Shabd Vyas — AI Engineer
Website: https://shabdvyas.in
LinkedIn: https://www.linkedin.com/in/shabdvyas
