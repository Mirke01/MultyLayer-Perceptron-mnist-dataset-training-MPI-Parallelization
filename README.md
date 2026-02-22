# MultyLayer-Perceptron-mnist-dataset-training-MPI-Parallelization
This repository contains a C++ implementation of Multilayer Perceptron (MLP) training on the MNIST grayscale image dataset, developed with a primary focus on parallelization rather than model accuracy.

The project includes two versions of the training pipeline:

A fully sequential baseline implementation

An MPI-parallelized version using distributed computation

The goal of this work is to analyze performance scaling and execution time improvements when training neural networks in a distributed environment. Different network sizes (number of layers and neurons per layer) are tested to evaluate how parallelization impacts computational efficiency as model complexity increases.

The MNIST dataset is used as a standardized benchmark, where input images (28x28 grayscale) are flattened and fed into a configurable MLP architecture. The implementation includes forward propagation, backpropagation, weight updates, and basic evaluation metrics.

The emphasis of the project is:

Computational performance comparison (sequential vs MPI)

Scalability behavior with increasing network size

Distributed workload management using MPI

Practical understanding of parallel neural network training in C++

Accuracy optimization and advanced deep learning techniques are intentionally not the primary focus. Instead, the project explores how classical neural network training behaves under distributed computing constraints.

This repository is intended for educational, experimental, and performance analysis purposes.
