# Custom encoders

An encoder is the first module of a network: it turns each observation row into the features the dense layers read.
RocketForge ships one, the entity encoder that [encoder plans](../AddingABot.md#choose-the-network) describe.
A bot can also bring its own, written in the bot's folder and registered by name,
so a network layout that belongs to one bot never has to be added to RocketForge.

`ForgeTrainingTests/CustomEncoder/` holds a complete working example, which the test suite trains with.
Its kernels run in collection and in the update, with a backward pass of their own.

## Write the encoder

An encoder is a `torch::nn::Module` that also derives from `RocketForge::Encoder`
(`RocketForgeInference/Networks/Encoders/Encoder.h`).
Put it with the agent, in `<Name>Agent/src/`, so it builds into the trainer and into the RLBot runner alike.
RocketForge's Git repository ignores `Bots/*/`, so your encoder stays private unless you publish the bot.

```cpp
#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>
#include <RocketForgeInference/Networks/Layers/LinearInitialization.h>

namespace Example {
	class RowEncoderImpl : public torch::nn::Module, public RocketForge::Encoder {
	public:
		static RocketForge::EncoderShape Describe(const nlohmann::json& settings) {
			return {.outputWidth = settings.at("width").get<int>(), .normalizedPrefix = settings.at("prefix").get<int>()};
		}

		explicit RowEncoderImpl(const RocketForge::EncoderBuild& build) {
			const int width = Describe(build.settings).outputWidth;
			_projection = register_module("projection", RocketForge::MakeLinear(build.obsWidth, width, build.generator));
		}

		torch::Tensor forward(torch::Tensor rows) { return torch::silu(_projection(rows)); }

		torch::Tensor ForwardWithActivations(torch::Tensor rows, std::vector<torch::Tensor>& hidden) override {
			return forward(std::move(rows));
		}

	private:
		torch::nn::Linear _projection{nullptr};
	};

	TORCH_MODULE(RowEncoder);
}

REGISTER_ENCODER("ExampleRowEncoder", Example::RowEncoder)
```

The pieces RocketForge needs:

- **`Describe(settings)`** returns the encoder's shape for a set of settings, without building it.
  `outputWidth` is the width of the features.
  `normalizedPrefix`, from 1 to the observation width, is how many leading observation features the stage's `obsStandardization` setting standardizes;
  the rest of the row reaches the encoder as the observation builder wrote it.
  Both must be positive.
  Throw `std::invalid_argument` for settings the encoder can't build.
  A missing or mistyped setting that `at()` or `get<>()` rejects is reported the same way.
- **The constructor** takes a `RocketForge::EncoderBuild`: the observation width, the settings, and an optional random generator.
  Draw initial weights from that generator when it is set, as `MakeLinear` does, so a seeded run starts from the same weights.
- **`forward(rows)`** maps `[rows, obsWidth]` observation rows to `[rows, outputWidth]` features with LibTorch operators.
  It must work on every device, because CPU inference and builds without CUDA kernels run it.
- **`ForwardWithActivations(rows, hidden)`** is `forward` for callers that differentiate the gradient they get back, such as the Fisher penalty.
  Every step on this path needs a second derivative, which [a kernel's backward pass](#a-kernel-that-runs-in-the-update) has to provide itself.
  It can append activations to `hidden` for the learner's channel statistics, or append none.
- **`REGISTER_ENCODER(name, holder)`** registers the `TORCH_MODULE` holder under the name saved with trained models.
  Write it once, in the encoder's own `.cpp` file, with the name as a string literal:
  the [source export](#play-in-rocket-league) finds the encoder's file by that call.

Two rules follow from how RocketForge copies and checks networks:

- Keep everything the encoder learns in registered parameters (`register_parameter`, or `register_module` for layers that hold them).
  A copy of a network, such as a version snapshot or an opponent, is rebuilt from the settings and then given the parameters.
  A registered buffer isn't copied.
- When a network builds the encoder, it runs `forward` once on a single all-zero row to check the width of the features.

## Select it in the agent

```cpp
obsBuilderName = "EntityObs";
ConfigureCustomEncoder("ExampleRowEncoder", {{"width", 192}, {"prefix", RocketForge::EntityObsLayout::CARS_BEGIN}});
policy.layerSizes = {256};
critic.layerSizes = {256, 256};
```

`ConfigureCustomEncoder(name, settings)` gives the policy and the critic each their own encoder,
and sets both to four 256-wide dense layers; set `layerSizes` after the call to change them.
Pass shared dense widths as a third argument to place one encoder before both branches instead.
To give the policy and critic different settings, set `policy.customEncoder` and `critic.customEncoder` directly;
their `normalizedPrefix` must match, because one set of statistics standardizes the rows for both.

The helper doesn't choose an observation builder.
Set `obsBuilderName` to the builder the encoder reads, which can be the bot's own, registered with `REGISTER_OBS_BUILDER`.

RocketForge runs a network with a custom encoder as it runs one with the stock entity encoder.
Only the prefix is standardized, and recent opponents run one inference per opponent slot instead of batching their weights.

## What is saved

The encoder's name and settings are part of the agent's setup.

- They are written to each segment's saved setup and feed its setup hash.
  Changing either on an existing build means starting a new build, like any other network change.
- Every checkpoint records them too, and a network refuses weights saved with other settings, even when every tensor has the same shape.
- RLBot, Model Benchmark, and exported bots restore the encoder from the saved setup.
  A program that doesn't hold the encoder's code refuses the model and names the encoder it lacks.

Treat the name and the meaning of each setting as permanent once a model is trained.
Put everything that changes the computation into the settings, so two different networks never share an identity.
Write out a setting that has a default in the agent, rather than leaving it for the encoder to fill in:
the saved settings are compared as written.

## Reduced-precision inference

When a stage runs inference in FP16 or BF16, RocketForge runs the network under CUDA autocast.
An encoder that does nothing more runs its `forward` there, and LibTorch converts each weight on every pass.

To read converted weights from a cache instead, override two functions:

- `ReducibleWeights()` names the weights, and whether each copy must hold the transpose.
- `ForwardReduced(rows, weights)` runs the pass with that pass's copies, which are already in the autocast type.

RocketForge copies the current weights again before each of those passes.

## CUDA kernels in the bot's folder

A bot compiles its own `.cu` files with the settings RocketForge uses for its model kernels.
In the bot's `CMakeLists.txt`:

```cmake
rocketforge_add_cuda_kernels(ExampleBotKernels ExampleAgent/src/Kernels/RowGateKernel.cu)
if(TARGET ExampleBotKernels)
    target_sources(Agents INTERFACE $<TARGET_OBJECTS:ExampleBotKernels>)
endif()
```

The library exists only in a build that has the model kernels.
A CPU-only libtorch, `ROCKETFORGE_CUDA_MODEL_KERNELS=OFF`, and the `rlbot` preset all build without them,
so guard the code that launches a kernel:

```cpp
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include "Kernels/RowGateKernel.cuh"
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#endif
```

`RocketForgeInference` defines both macros for everything that links it.
The agent's `file(GLOB_RECURSE ...)` collects `.cpp` and `.h` files only, so a `.cu` file is built by the kernel library alone.

A kernel is a faster path to the values `forward` already computes, never the only path:

- Keep the LibTorch operators as the fallback for CPU, for inputs the kernel doesn't handle, and for a driver that can't load it.
  `CudaModelKernelAvailable<&Status>(device, "name")` checks the kernel once per device and logs the outcome.
- A kernel without a backward pass can only run on a tensor that records no gradient: check `requires_grad()`.
  That covers collection and play, and leaves the update to the LibTorch operators.
- Launch on `c10::cuda::getCurrentCUDAStream()` under a `c10::cuda::CUDAGuard`, and follow the launch with `C10_CUDA_KERNEL_LAUNCH_CHECK()`.
- Don't copy tensor values to the host in the forward pass (`item()`, `cpu()`, a count of a mask).
  [Collection](../Concepts/Collection.md) captures the policy's forward pass in a CUDA graph and replays it, and a pass that synchronizes can't be captured.

### Building blocks that RocketForge provides

These headers are public so a bot's encoder and kernels can reuse them.

| Header | What it offers |
|---|---|
| `RocketForgeInference/Networks/Layers/FusedEncoderLayers.h` | The stock fused layers: token embedding, attention reads, feed-forward and dense layers, row norms, and weight conversion. Kernel builds only. |
| `RocketForgeInference/Networks/Layers/SingleQueryAttention.h` | One-query attention over packed keys and values. Kernel builds only. |
| `RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.h` | A layer norm whose second backward pass, which the Fisher penalty needs, is one kernel. |
| `RocketForgeInference/Networks/Layers/ProjectionBias.h` | Linear projections whose bias a later kernel adds. |
| `RocketForgeInference/Networks/Layers/ModelActivation.h` | SwiGLU and the other hidden activations. |
| `RocketForgeInference/Networks/Layers/LinearInitialization.h` | `MakeLinear`, a linear layer initialized from a given generator. |
| `RocketForgeInference/Kernels/CudaModelKernelSupport.h` | `CudaModelKernelAvailable`, the per-device kernel check. |
| `RocketForgeInference/Kernels/TensorCore.cuh` | Tensor-core multiply fragments and 16-bit channel packs, for `.cu` files. |
| `RocketForgeInference/Kernels/RowProducts.cuh` | Chains of matrix products over a tile of rows, for `.cu` files. |
| `RocketForgeInference/Kernels/SwiGLUGate.cuh` | SwiGLU's gate and its backward pass, rounded as LibTorch rounds them. |
| `RocketForgeInference/Kernels/ProjectedValue.cuh` | Adding a projection's deferred bias inside a kernel. |

A kernel source includes the `.cuh` headers by their full path, such as `<RocketForgeInference/Kernels/SwiGLUGate.cuh>`.
The two headers marked "kernel builds only" declare functions that exist only where the model kernels are built,
so call them inside the same `RG_CUDA_SUPPORT` and `RG_CUDA_MODEL_KERNELS` guard as a kernel of the bot's own.

### A kernel that runs in the update

The update differentiates the forward pass, so a kernel that runs there needs a backward kernel too.
Wrap the pair in a `torch::autograd::Function`:

```cpp
struct GateFunction : torch::autograd::Function<GateFunction> {
    static Tensor forward(torch::autograd::AutogradContext* context, const Tensor& projected) {
        context->save_for_backward({projected});
        return RunGate(projected);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context, torch::autograd::variable_list gradients) {
        const Tensor projected = context->get_saved_variables()[0];

        if (torch::GradMode::is_enabled())
            return {GateGradientFromOperators(projected, gradients[0])};

        return {RunGateBackward(projected, gradients[0].contiguous())};
    }
};
```

- Call `GateFunction::apply(projected)` when `projected.requires_grad()`, and the forward kernel directly otherwise.
- Gradient mode is on inside `backward` when the gradient will itself be differentiated, as the [Fisher penalty](../Concepts/PolicyUpdates.md#the-fisher-penalty)'s is.
  A kernel's output has no derivative, so that case computes the gradient from LibTorch operators.
- Training in FP16 or BF16 gives the kernel 16-bit tensors.
  Compile it for the types the bot trains in, and fall back to the operators for any other.
- Compare the backward kernel's gradients with LibTorch's in a test, in each type, before training with it.

`GatedRowEncoder.cpp` and `RowGateKernel.cu` in `ForgeTrainingTests/CustomEncoder/` are this example in full.

## Play in Rocket League

The RLBot runner builds every agent's sources, so a registered encoder is available to it.
It builds without the model kernels and runs the encoder's `forward`.

A [bot-pack submission package](RLBot.md#package-a-bot-for-the-rlbot-bot-pack) is built from source by whoever receives it.
It contains the `.cpp` and `.h` files of every encoder the saved setup names, followed through their includes, and none of the bot's `.cu` files.
The export refuses an encoder registered in the agent's own source file, which a package leaves out.
A bot whose encoder must stay private can't be submitted as a source package.

## Limits

- An encoder replaces the first module of a network; the dense layers and the output head after it are RocketForge's.
- An encoder changes the network, not how it trains; a bot's own loss or auxiliary task is a [training add-on](TrainingAddOns.md).
