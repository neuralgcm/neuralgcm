# Installation

For best performance, we recommend running NeuralGCM models on a computer with
an attached GPU or TPU. Otherwise, performance will be slow.

## NeuralGCM v2 (development / GitHub)

NeuralGCM v2 models are built on [Terrax](https://github.com/neuralgcm/terrax),
[Coordax](https://github.com/neuralgcm/coordax),
[Flax NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html),
[JAX](https://github.com/jax-ml/jax), and
[Dinosaur](https://github.com/neuralgcm/dinosaur). Install the latest version
directly from GitHub:

```bash
pip install git+https://github.com/neuralgcm/neuralgcm.git
```

## Legacy v1 release (PyPI)

To run legacy v1 checkpoints (see {doc}`./legacy/index`), you can install the
published PyPI release:

```bash
pip install neuralgcm
```
