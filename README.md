# Tensor Atlas and Convolution Kernel Learning

## Interactive demos

- [Try the 2D convolution simulator](https://jai2992.github.io/tensoratlas/learn/convolution/) with a worked 5×5 input and adjustable stride and padding.
- [Explore the ONNX graph viewer](https://jai2992.github.io/tensoratlas/learn/onnx-graph-viewer/) and trace a tensor from convolution to pooling in the sample CNN.
- [Compare four convolution types](https://jai2992.github.io/tensoratlas/learn/convolution-types/) and inspect the input channels used by each output cell.

## Run Tensor Atlas

The workspace includes a local browser app for exploring ONNX graphs, model metadata, operator attributes, tensor connections, and bounded initializer previews. The built-in synthetic graph can be opened without selecting a model file. Models are parsed in a browser worker; convolution previews use embedded model weights with deterministic generated activations.

```bash
npm install
npm run dev
```

Open the local URL printed by Vite and upload one `.onnx` file, or choose the synthetic sample from the start screen. This version supports single-file ONNX models with embedded tensor weights. Search and filter the graph, select a layer to inspect its attributes and connections, and preview initializer values 32 at a time. Select a supported operator and choose **Open simulation** to play or step through its output cells, inspect individual calculations, and edit the example tensors. Simulations use small built-in tensors and settings. Activation plots track the current sample as you play, step, or inspect an output cell.

To create a production bundle, run `npm run build`. The generated static site is written to `dist/`.

---

The remaining sections record the hands-on kernel learning plan and concepts covered so far.

This README records the interactive learning plan and the concepts covered so far. The goal is to understand convolution, write and optimize kernels, and eventually run a small ML model using those kernels.

## Learner profile and preferences

- Current platform: x64 CPU.
- Longer-term interest: portable concepts that can transfer to other and custom accelerators.
- Python: comfortable.
- C++: can manage; wants to strengthen it for efficient kernel work.
- Linear algebra: wants a refresher as needed.
- Teaching style: interactive, with exercises and evaluation. Give hints and feedback, but let the learner write the code; do not provide a complete solution unless asked.

## Roadmap

1. **Tensor and convolution fundamentals** — Shapes, indexing, strides, padding, and output dimensions.
2. **Convolution by hand** — Sliding windows, filters, channels, bias, and MAC counting.
3. **Python reference implementation** — Explicit loops first; compare results against a trusted library later.
4. **Convolution types** — 1D/2D/3D, grouped, depthwise, pointwise, dilated, strided, transposed, and separable convolution.
5. **Convolution implementation strategies** — Direct convolution, im2col plus matrix multiplication, data layouts, and memory movement.
6. **A small CNN** — Build a simple inference model from convolution, activation, pooling, and classification layers.
7. **C++ CPU kernel** — Translate the reference into a correct scalar CPU kernel with a clear tensor interface.
8. **Reducing work in small models** — Count MACs and parameters; explore depthwise-separable layers, bottlenecks, channel counts, kernel sizes, and stride.
9. **CPU optimization** — Measure performance; study cache reuse, loop order, tiling, SIMD/vectorization, parallelism, and memory bandwidth.
10. **Datatype experiments** — Start with `float`; then evaluate supported reduced-precision and quantized options, numerical error, overflow, and accumulation types on the actual target.
11. **Run a model with custom kernels** — Integrate weights, bias, activations, and custom convolution calls; compare end-to-end outputs.
12. **Transfer to accelerators** — Preserve the mathematical/reference tests while adapting memory layouts, execution model, and datatype choices to each accelerator.

### C++ datatype starting point

Use `float` for the first correctness-oriented CPU implementation. Avoid assuming that a C++ type is fast just because it is smaller: instruction support, compiler/toolchain, alignment, layout, and conversion overhead all matter.

- `float`: practical baseline for the first CPU kernel.
- `double`: use only when extra precision is required; it is not generally the first choice for inference.
- `std::int8_t` / `std::uint8_t`: possible quantized representations; require explicit scale/zero-point handling.
- `std::int32_t`: common wider accumulator for integer products; verify worst-case sums cannot overflow.
- Half precision: representation and efficient operations vary by platform and compiler; choose after identifying the target hardware.

Datatype decisions will be made with measurements and accuracy checks on the target, rather than assumed in advance.

## Concepts covered so far

### Convolution shapes

For a channels-first 2D convolution:

- Input: `(Cin, H, W)`
- Weights: `(Cout, Cin, Kh, Kw)`
- Output: `(Cout, Hout, Wout)`

Each filter contains a weight slice for every input channel and produces one output channel. At one output position, the input patch from each channel is multiplied element-by-element by its matching filter slice. The products are summed within each channel, then the channel sums are added to produce one scalar output value (plus optional bias).

This is an elementwise product followed by a sum (a dot product over the flattened patch), not ordinary 3x3 matrix multiplication.

For dilation 1, the output dimensions are:

```text
Hout = floor((H + 2*P - Kh) / S) + 1
Wout = floor((W + 2*P - Kw) / S) + 1
```

where `P` is symmetric padding and `S` is stride. With dilation `D`, replace `K` in the effective span with `D*(K-1)+1`.

### MAC counting

For a standard dense convolution, the conventional MAC count is:

```text
MACs = Cout * Hout * Wout * Cin * Kh * Kw
```

Example discussed: input `(1, 5, 5)`, two 3x3 filters, stride 1, no padding. Output shape is `(2, 3, 3)`, and the conventional count is `2*3*3*1*3*3 = 162 MACs`.

With two input channels and two output channels under the same spatial setup, output shape is `(2, 3, 3)` and the count is `324 MACs`. Two input-channel contributions are summed into each output value; they do not create extra output channels.

Padding values are zero. A conventional dense MAC count still counts the full filter footprint at every output location. An implementation may skip known-zero padded products, reducing actual arithmetic at edges, if doing so is worthwhile. Skipping these products does not change output dimensions.

## Current lesson: implement a Python reference

The current exercise is to write the code independently, with coaching and review rather than receiving a finished implementation.

### Exercise setup

- Input is a 5x5 matrix containing 1 through 25 row by row.
- One 3x3 filter contains 1 through 9 row by row.
- One input channel and one filter.
- Stride 1, padding 0.
- Expected output shape: `(1, 3, 3)` (or a 3x3 matrix if channel dimensions are not represented yet).
- Expected top-left output: `411`.

The top-left patch is:

```text
1   2   3
6   7   8
11 12  13
```

It is multiplied element-by-element by the filter values 1 through 9, and all nine products are added, yielding 411.

### Guidance for the next coding step

The learner already has the input and filter matrices and a 3x3 output allocation. To add patch movement:

1. Keep the outer loops over output row and output column.
2. For each output location, initialize a scalar accumulator to zero.
3. Add loops over filter row and filter column.
4. Use the output location plus filter offset to index the input patch.
5. Multiply that input value by the corresponding filter value and add it to the accumulator.
6. Store the accumulated scalar into the current output location.

The learner should write this change and share the attempt for review. Next, generalize to multiple input channels and filters, then add stride and padding.

## Progress tracker

- [x] Understood that one filter produces one output channel.
- [x] Understood that a filter spans all input channels and sums their contributions at each output position.
- [x] Identified the 3x3 operation as elementwise products plus a sum, not matrix multiplication.
- [x] Correctly counted 81 MACs for one 3x3 output channel in the single-channel, 3x3-output example.
- [x] Correctly identified that two input channels double the work per output value while preserving the number of output channels.
- [ ] Complete the explicit-loop, single-channel Python convolution.
- [ ] Extend the reference to multiple input channels and multiple filters.
- [ ] Add stride and padding, and verify output shapes and values.
- [ ] Build and optimize a C++ x64 CPU kernel.
- [ ] Run a small model using the custom kernels.
