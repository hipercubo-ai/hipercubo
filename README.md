# Hipercubo

> **Preview.** An early version of the idea: the code, the numbers and the API may still change.

A neuron in which the class is the face the energy drains through. See it working at
[hipercubo-ai.github.io](https://hipercubo-ai.github.io/).

![The neuron](docs/1-neuron.svg)

The neuron is a hypercube of cells. Each cell splits the energy it receives
among its neighbours (a `softmax` of trainable logits), and the energy that
crosses the border leaves through one of the faces. The face through which
the most energy leaves is the answer: there is no output layer, and the
probability comes from conservation of energy itself.

In d dimensions the hypercube has 2d faces, so more dimensions give more
classes:

![More dimensions, more exits](docs/2-dimensions.svg)

## The input becomes a place

Each piece of the input (an n-gram, a token) picks a row of a table that says
**where** it lands in the hypercube: a center, a width and a dose. The piece
becomes a blob of energy, and the input is the sum of the blobs. The
hypercube decides **where** each place drains to.

The two things stay separate and visible: knowledge about the input lives in
the address of each piece, and the hypercube is a small, fixed terrain. In 8D
there are 256 cells and 16 faces, and the whole terrain is 4,096 numbers.

## What is new, and what is not

Routing is linear in the energy: the whole trip through the hypercube can be
compiled into a cells × faces matrix (`Hipercubo.matrix()`). So the hypercube
gains no computing power from being a hypercube. What changes is the shape of
the parameters: each piece is a place in space, each cell is a direction, and
the class is geometry. That gives a model you can look inside, and an output
that is already a probability distribution, because energy is conserved.

## The cost does not grow with the input

The trip through the hypercube happens only once, on the energy already
summed over all pieces. Whether the input has 20 or 20,000 pieces, the neuron
routes the same cells. Only the sum of the blobs grows, linearly in the
number of pieces. And since the matrix is fixed, each row of the table can be
compiled ahead of time into what it delivers to each face: classifying
becomes looking up rows, summing and normalizing.

## Applications

- [hipercubo_lingua](https://github.com/hipercubo-ai/hipercubo_lingua):
  language detection. An 8D hypercube, one face per language: 96.0% on
  20-character snippets across 16 languages, in a one-file JavaScript library.
- [hipercubo_codigo](https://github.com/hipercubo-ai/hipercubo_codigo):
  programming-language detection. Same neuron, one face per language: 98.6% on
  whole files and 91.3% on 100-character snippets across 16 languages, in a
  one-file JavaScript library.

## Run

```bash
pip install torch
python3 hipercubo.py      # checks that all the energy leaves through the faces
```
