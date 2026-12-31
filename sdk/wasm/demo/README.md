# Vein in the browser

Finds objects in your camera's picture. The model runs in the page; nothing is uploaded, and the
page's security policy forbids it to send anything elsewhere.

From the top of the repository:

```sh
blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
python3 -m http.server 8000 --bind 127.0.0.1
```

Open <http://127.0.0.1:8000/sdk/wasm/demo/> and choose a model file. Any safetensors or `.vein` file
works that says how to prepare a picture and read the answer, for example one written by
`vein train` or `vein finetune`. ONNX and GGUF files need `vein export` first.
