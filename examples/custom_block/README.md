# A block of your own

Vein runs blocks it has never heard of. You write one in your own repository, with Vein as a submodule, and change nothing in Vein.

The example is the residual block of ConvNeXt ([Liu et al., 2022](https://arxiv.org/abs/2201.03545)).

| Folder | What it holds |
|---|---|
| `block/` | the block, a network that uses it, and tests: every gradient is compared with a measured slope |
| `tune/` | a program that trains the network, freezes its first layer and teaches it something new |
| `lib/` | the functions of `vein.h` with the block built in, for C and WebAssembly |
| `template/` | the two files an outside repository needs besides these folders |

## Start your own repository

```sh
mkdir my-block && cd my-block && git init
git submodule add https://github.com/welldropp/vein.git vein
cp -r vein/examples/custom_block/block vein/examples/custom_block/tune vein/examples/custom_block/lib .
cp vein/examples/custom_block/template/workspace.blood .
cp vein/examples/custom_block/template/gitignore .gitignore
blood test block tune
blood run tune.main -- tuned.safetensors
```

Your repository doesn't need Vein's own submodule.

## Put your block in

1. **Write `forward`** in `block/block.blood` with the operations of `vein.Tape`. They know their gradients, so you write none. Pictures are `[n, h, w, c]`.
2. **Write `shape`.** It gets the sizes from a model file, which may be damaged or hostile. Return `.None` for anything `forward` can't handle.
3. **Change `add`**, which names the parameters and gives them their first values. Use the names of your PyTorch module, and its checkpoints load.
4. **Change `sizes()`** in `block/block_tests.blood` and run the tests.

In the model file the block is one step: `custom ID P...`, with the names of its parameters. [`docs/FORMAT.md`](../../docs/FORMAT.md) describes the rest of the file. If you have several blocks, give each its own number and choose by `id`.

Parameters arrive with PyTorch's order of numbers, as matrices: the last dimension is kept and the others are multiplied together. `t.reshape` and `t.permute` bring them into shape, as the example does for its kernel.

## Use it from C or a browser

```sh
blood build convnext.lib --emit cdylib -o build/libconvnext.so
blood build convnext.lib --opt s --target wasm32-unknown-unknown --emit cdylib -o build/convnext.wasm
```

Both have the functions that `vein.wasm` has: loading and running a model, `vein_model_predict` and videos. The WebAssembly module works with `vein/sdk/wasm/vein.mjs`, demo page included. `--opt s` keeps it below 500 KB; without it, some networks run faster.

Custom blocks run on Vein's own engine, not on Heme, and are not exported to ONNX.
