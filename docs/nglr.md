# NGLR correction

NGLR trains a fresh native C++ network for each compression call, using the
original input and the CAESAR foundation-model reconstruction. It does not load
a pretrained NGLR checkpoint. The network is implemented in `CAESAR/models/nglr_network.cpp` and uses seven
reconstruction feature channels, residual Conv3D/GroupNorm blocks, eight causal
Lorenzo context channels, and a pointwise fusion network.

Select NGLR and its training options through `CompressionConfig`:

```cpp
#include <caesar/models/caesar_compress.h>
#include <caesar/models/caesar_decompress.h>

// data is the application's input tensor.
CompressionConfig config;
config.memory_data = data;
config.n_frame = 8;
config.correction_method = caesar::CorrectionMethod::NGLR;
config.nglr_options.epochs = 50;

Compressor compressor;
auto result = compressor.compress(config, 0.001f);
Decompressor decompressor;
auto reconstructed = decompressor.decompress(result);
```

`CorrectionMethod` has fixed byte values `GAE=0`, `LBRC=1`, and `NGLR=2`.
GAE remains the default. Decompression uses the method stored in the result.
There is no independent decoder choice that can disagree with the saved data.

Quantization normalizes by the original input's range, checks reconstructed
NRMSE, and selects a feasible step with a bounded search. Reflected tail frames
are removed before NGLR statistics, training, and coding. Inputs already within
the bound need no model; constant fields are reconstructed from their saved
constant value. NGLR currently accepts float32 tensors. Precision or integer-range
failures raise errors instead of looping indefinitely or overflowing.

Training uses AdamW and the Charbonnier objective. Subtracting its constant
`1e-6` floor makes exact zero loss observable without changing gradients.
Training stops after **three consecutive zero-loss epochs**, or the configured
epoch limit; a nonzero epoch resets the counter. The best epoch's weights are
retained. Zero neural loss concerns prediction of quantized residuals; it does
not replace the separate reconstructed-NRMSE check.

Normalization, the quantization-step search, and training use the compressor's
device. CUDA model builds keep repeated quantization checks on the GPU.
Strict diagonal correction encoding and
decoding default to CPU float32 network inference. This makes the NGLR
predictor execution path consistent; it does not resolve the foundation model's
existing GPU-to-CPU latent-index portability issue. Training precomputes block
layout and scale estimates, and builds contexts per minibatch to limit retained
context memory. Large block/batch configurations still require substantial memory.
Correction encoding reuses the quantized field and normalized reconstruction
from training; the standalone encoder processes one block at a time.

The direct NGLR API accepts an optional `codec_device` for compression and
decompression. Use the same device for both predictor paths. Final quantized
data and normalized reconstruction are moved to the codec device after
training. Bitplane/Zstd processing uses CPU data.

## Python callers and platform support

Only automatic release of Python's global interpreter lock (GIL) is specific
to Linux. Native C++ callers can use NGLR on other supported platforms
without a Python dependency.

When a Python binding such as ADIOS2 calls `nglr::compress()` with the GIL
held, PyTorch can reject `loss.backward()` during training. On Linux, if the
host process exposes the CPython thread API, NGLR releases the GIL for
compression and restores it on return or exception.

On other platforms, or when the host hides those symbols, the Python binding
must release the GIL around the native compression call. This applies to both
CPU and CUDA training. Decompression does not run `backward()`.

## Saved metadata

`CompressionResult` contains `nglrMetaData` and `nglr_comp_data`. Metadata schema 1
identifies this native network layout and includes correction/constant flags,
input shape, normalization and quantization scalars, causal context scales,
block dimensions, architecture dimensions, and named float32 weights with their
shapes. Decode validates schema, dimensions, parameter names/shapes/counts, and
finite weights. No model-directory path is required at decode time.

The existing CLI and C/D test metadata writers now carry these fields for NGLR.
Their one-byte correction tags retain the old GAE/LBRC values. New NGLR files
require updated readers. Compression ratios in C/CD include NGLR model and
correction bytes. The implemented version-1 CAESAR serializer also preserves all NGLR metadata,
weights, and correction bytes through `serialize`/`deserialize` and `save`/`load`;
see [saving complete results](public_api.md#saving-complete-results).

External ADIOS2 integration is complete. The
NGLR fields above are part of the serialized result used by that integration.

## Commands and verification

```sh
build/CAESAR/caesar compress input.bin --shape 1,1,20,256,256 \
  --error-bound 0.00001 --correction nglr --n-frame 8
build/tests/test_caesarC 0.00001
build/tests/test_caesarD
build/tests/test_caesarCD
```

The C/D/CD programs retain their existing dataset paths and error-bound settings.
To test a correction method, edit the clearly marked `correction_method` constant
in `test_caesarC.cpp` or `test_caesarCD.cpp`; it defaults to `GAE`. The D test reads
the method saved by C. There is no correction command-line argument for these tests.
These commands are for later user-run pipeline validation, not unit tests.

The standalone correction test runs with:

```sh
build/tests/test_NGLR
```

It checks NGLR training, saved weights, correction reconstruction, and invalid
inputs. Full-pipeline accuracy and cross-device portability require separate
round-trip validation.
