# 1. Installation

You build Vein from its source. It takes a few minutes, and the later pages start where this one ends.

> **Don't run `pip install vein`.** That name on PyPI belongs to another project. Vein's Python package is called `vein-cv` and imported as `vein`. It hasn't been released to any package index yet; you install the wheel you build in step 4.

## What you need

| | Version | For |
|---|---|---|
| Linux on x86-64 (AVX2) or arm64, or macOS on Apple silicon | glibc 2.34 or newer on Linux | everything |
| [Blood](https://github.com/anomalyco/blood#get-started) | 0.0.28 | building |
| Clang | 16 or newer | building |
| Python | 3.9 or newer | the Python package |
| `wasm-ld`, from LLVM's `lld` | any recent | the WebAssembly module |
| Node.js | 18 or newer | trying the module outside a browser |

Windows isn't supported.

The intended package-manager command after the owner publishes the verified tag is `blood pkg add github:welldropp/vein@v0.0.1`. Package-manager compatibility is still being verified. Until then, follow the source installation below.

## 1. Get the source

```sh
git clone https://github.com/welldropp/vein.git
cd vein
git submodule update --init
mkdir -p build
```

All commands in this manual are typed in this folder.

## 2. Build the library

```sh
blood build vein.native --emit cdylib -o build/libvein.so
```

```text
ok: built vein.native -> build/libvein.so
```

On macOS, write `build/libvein.dylib` wherever this manual says `build/libvein.so`.

## 3. Make a place for the Python packages

```sh
python3 -m venv .venv
. .venv/bin/activate
```

## 4. Build and install the Python package

```sh
pip wheel --no-deps -w dist sdk/python
pip install dist/vein_cv-*.whl
```

The wheel holds the library, so it also works on machines without Blood. Only NumPy is needed beside it. To export networks from PyTorch, install that too:

```sh
pip install torch safetensors
```

Check it:

```sh
python -c "import vein; vein.Library(); print('vein', vein.__version__)"
```

```text
vein 0.0.1
```

## 5. Build the command

```sh
blood build vein.cli.main -o build/vein
build/vein --version
```

```text
...0.0.1...
```

It is one file that needs nothing else. Copy it to a folder on your `PATH` if you like.

## 6. Use it from C

`sdk/include/vein.h` and the library from step 2 are all you need. The header works with C99, C11 and C++.

```c
/* build/hello.c */
#include <stdio.h>
#include "vein.h"

int main(void) {
    uint32_t v = vein_abi_version();
    printf("interface %u.%u\n", (unsigned)(v >> 16), (unsigned)(v & 0xffff));
    return 0;
}
```

```sh
clang -std=c11 -Isdk/include build/hello.c build/libvein.so -Wl,-rpath,"$PWD/build" -o build/hello
build/hello
```

```text
interface 1.0
```

## 7. Build the WebAssembly module

```sh
blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
node --input-type=module -e '
import { readFileSync } from "node:fs";
import { instantiate } from "./sdk/wasm/vein.mjs";
await instantiate(readFileSync("build/vein.wasm"));
console.log("ready");'
```

```text
...ready
```

## 8. Use it from Blood

Vein is a workspace of several packages, and it contains a git submodule, which `blood pkg add` refuses to fetch from an address. So put Vein beside your own package and add it by its folder. Your project then looks like this:

```blood
// build/myapp/workspace.blood
Workspace {
    toolchain: "0.0.28"
    members: ["app", "vein/core", "vein/io", "vein/cv", "vein/models"]
}
```

```blood
// build/myapp/app/package.blood
Package {
    name: "app"
    caps: [.Scheduler, .Stdio, .Fs, .Env]
}
```

```blood
// build/myapp/app/main.blood
namespace app

/// Runs a network with fresh weights on a grey picture.
pub fn main() needs { std.sys.Stdio } fails { vein.Error, std.sys.IoError } {
    provide { std.tasks.PoolTasks, vein.NoCustom } {
        let file = vein.models.by_name("mobilenet_v2", vein.models.Classes { count: 10, height: 224, width: 224 })?
        let net = vein.Infer.new(vein.Model.load(file)?)
        let grey = Vec.filled<f32>(224 * 224 * 3, 0.5)
        std.sys.Stdio.write_out("${net.run(1, grey).len()} scores\n")?
    }
}
```

Get Vein, add the two packages that the program names, and run it:

```sh
(
    cd build/myapp
    git init -q
    git submodule add https://github.com/welldropp/vein.git vein
    (cd app && blood pkg add ../vein/core && blood pkg add ../vein/models)
    blood run app.main
)
```

```text
...10 scores
```

Your project doesn't need Vein's own submodule.

## If something goes wrong

| You see | Do this |
|---|---|
| `VeinError: ... libvein` can't be found | Build it (step 2), or set `VEIN_LIB` to its path |
| `build/libvein.so is missing` while building the wheel | Step 2 comes before step 4 |
| pip says the wheel "is not a supported wheel on this platform" | It was built on another system, or your glibc is older than the file name says |
| `Illegal instruction` | The processor has no AVX2 |
| `wasm-ld` not found | `apt install lld`, or `brew install lld` |
| `refusing to export submodule from Git tree` | Use the folder, as in step 8 |
| `import vein` brings something else | `pip uninstall vein`, then step 4 again |

Next: [Quick start](02-quickstart.md)
