# Modular entity encoders

[Example.cpp](Example.cpp) builds two policies with the same `RocketForge::Model` used by training and inference.

| Policy | Token processing | Readout and dense head |
|---|---|---|
| 18-block transformer | A 320-feature controlled-car token makes 18 gated cross-attention reads with 10 heads. Each read is followed by a residual 1,280-wide SwiGLU network. | Normalize the controlled car, then apply a 320-wide projection, layer normalization, ReLU, and a 90-action output. |
| Attention pooling | Embed the controlled car, ball, and other cars at width 192. | A learned six-head query pools all present tokens. Four 256-wide SwiGLU layers feed the action output. |

## Set up an agent

In an agent constructor, the pooling policy takes two lines after the namespace imports.

```cpp
using namespace RocketForge::Entity;
using enum Tokens;

ConfigureEntityEncoder({.width = 192, .readout = {AttentionPool{All, 6}}});
policy.layerSizes = critic.layerSizes = {256, 256, 256, 256};
```

`ConfigureEntityEncoder(plan)` selects stock `EntityObs` for a stock input and installs separate policy and critic encoders.
With a packed custom input, select the observation builder that produces those groups in the agent.
To share an encoder and a dense layer, pass `{256}` as the second argument.
For an encoder-only shared head, set `sharedHead.encoder` directly, leave its dense list empty,
and set the observation builder and dense policy and critic heads on the agent.

The transformer repeats the following pair of layers.

```cpp
const auto read = [](Tokens memory) -> Block {
    const LayerOptions preNorm{.affine = false};
    return {
        CrossAttention{Self, memory, 10, KeyNorm::PerHead, Gate::DoubleSigmoid, preNorm},
        FeedForward{Self, 1280, RocketForge::ModelActivationType::SWIGLU, preNorm},
    };
};

plan.layers = {
    Repeat(3, {Repeat(2, read(InputEntitiesAndPads)), Repeat(4, read(InputEntities))}),
    Normalize{Self, false},
};
```

Each cycle reads the initial embeddings including pads twice, then the initial controlled car, ball, and other cars four times.
Only the controlled-car query changes between blocks.
Each occurrence has its own weights.
The example uses separate two-layer embeddings for the controlled car, ball, teammates, opponents, and three pad groups.
The packed row has 873 floats, including five trailing car-presence flags.
The executable supplies synthetic rows for this layout.
To run the same block schedule with the built-in observation builder,
replace the custom `.input` with `{.embeddingHidden = 320, .boostPadTokens = true}` and pass the plan to `ConfigureEntityEncoder`.
This uses stock game features and one token per boost pad.

## Choose the layers and readout

| Operation | Effect |
|---|---|
| `SelfAttention{All, 4}` | Every token in the selected group attends to that group. |
| `CrossAttention{Self, Field, 4}` | The controlled car attends to the latest ball and other-car embeddings. |
| `FeedForward{Field, 256}` | Apply the same token-wise network to each field token. Its hidden width counts features after activation. |
| `TransformerBlock{All, 4, 256}` | Self-attention followed by feed-forward, with independent residual connections. |
| `Normalize{Self}` | Normalize the current controlled-car embedding. |
| `SelfToken{}` | Return the controlled car's final features. |
| `MeanPool{Field}`, `SumPool{Field}`, `MinPool{Field}`, `MaxPool{Field}` | Reduce each feature over the selected present tokens. |
| `AttentionPool{All, 6}` | Use one learned query with six heads to summarize all present tokens. |

Attention and feed-forward layers default to pre-normalization with a residual connection.
For example, `SelfAttention{All, 4, {.norm = Norm::Post}}` normalizes after adding the residual.
Use `{.norm = Norm::None, .residual = false}` to replace the target with the operation's output.
`InputEntities` and `InputEntitiesAndPads` are read-only cross-attention memories normalized once from the original embeddings.
Live groups always reflect earlier layers.
Head counts must divide the embedding width.
Pool several groups or statistics by listing them in order, for example `.readout = {SelfToken{}, MeanPool{Field}, MaxPool{Field}}`.
The resulting dense input has three times the embedding width.

The stock row contract is documented in [Add a bot](../../../Documentation/AddingABot.md#choose-the-network).
Custom packed rows start with one controlled-car group and one ball group, followed by car groups and then optional pad groups.
Each group has its own embedding weights shared across its tokens.
Features are contiguous by group and token, followed by one presence flag per car in the same order.
When observation standardization is enabled, the controlled-car and ball prefix uses the rollout's frozen statistics.

## Give the big pads one token

`.input = {.bigPadTokens = true}` gives the six big pads one token, built from the controlled car's position and rotation in the stock `EntityObs` row,
so the observation doesn't change.
The token holds each big pad's value, position in the car's frame, and distance, in a fixed order.
The small pads are left out, and the pad values leave the controlled car's token.
It can't be combined with `boostPadTokens` or custom groups.
It's off by default, and a plan that doesn't use it saves and hashes as one that predates it.

Training refuses observation standardization with it, because the token reads the car's unstandardized position and rotation.

ExampleBot's policy reads the big-pad token in its first block only, and the cars and ball alone after that:

```cpp
plan.input = {.bigPadTokens = true};
plan.layers = {
    CrossAttention{Self, InputEntitiesAndPads, 5},
    FeedForward{Self, 1024},
    Repeat(2, {CrossAttention{Self, InputEntities, 5}, FeedForward{Self, 1024}}),
    Normalize{Self},
};
```

## Run the examples

Build the `EntityEncoderExample` target in a configured RocketForge build tree.
On Windows, use the x64 Visual Studio developer environment used by the [build instructions](../../../AGENTS.md#build-and-test).
From that environment, run `cmake --build <build-directory> --target EntityEncoderExample`.
When building only this target on Windows, put the installed LibTorch SDK's `lib` directory on `PATH` before launching `EntityEncoderExample.exe`.
The executable runs forward and backward passes for both policies and checks their gradients.
The `ModularEncoder.*` training tests cover numerical reductions, padding, fixed memory, snapshots, checkpoint reload, and PPO.
