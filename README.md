# Blood vision prototype

A feasibility test for a PyTorch-style framework in Blood (compiler v0.0.28). It trains a small
convolutional network on MNIST. It is not the framework itself.

- `app/gemm.blood`: matrix multiply (AVX2, multi-core)
- `app/tape.blood`: tensors, layers and automatic gradients
- `app/net.blood`: the network, the Adam optimiser and weight files
- `app/main.blood`: training
- `app/predict.blood`: read a digit from a PNG file, and the C function `vis_classify`
- `app/gradcheck.blood`: writes gradients so another framework can compare them
- `app/steps.blood`: times one training step
- `jpg/`: JPEG speed test and pixel dump
- `image/`: copy of `pkg/image` from the Blood repository
- `net.bin`: trained weights (98.44% on the MNIST test set)

Download the four MNIST `.gz` files into a folder, then run:

    blood build vis.main -o vis && ./vis path/to/mnist
    blood build vis.predict.main -o predict && ./predict net.bin digit.png
    blood build vis --emit cdylib --emit-header vis.h -o libvis.so
    blood build vis --target wasm32-unknown-unknown --emit cdylib -o vis.wasm
