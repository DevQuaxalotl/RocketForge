# Add a bot

A bot is a folder under `Bots/` with three things in it:
an agent, which plays; a training plan, which says how the agent learns; and the files that RLBot needs to run it in Rocket League.
You make a new bot by copying ExampleBot under a new name, and then changing the copy.

The first sections of this page create the bot and show where to change things.
The rest covers one topic at a time, so you can skip to what you need.
[Choose the network](#choose-the-network) is the longest part, and your first bot doesn't need it: the network it starts with works.

If you have a bot written for an older RocketForge, see [Upgrade to the new learner](UpgradingToTheNewLearner.md) instead.

## Create a bot

Before you start, [build RocketForge](GettingStarted.md#build-rocketforge).
Then choose a name of letters and digits, such as `MyBot`.

1. Create the bot's folder in one of these ways:
   - **GUI:** on the **Training** tab, click **New Bot** next to the agent selector, and enter the name.
   - **Console:** run `ForgeConsoleTrainer create-bot MyBot`.
     For more information, see [`create-bot`](CLI/ConsoleTrainer.md#create-bot).

   If the name can't be used, you get the reason and nothing is written.
1. Reconfigure and rebuild RocketForge.
   A bot is C++ code that's compiled into the programs, so it doesn't exist for them until you do this.
   - **GUI:** on Windows, click **Rebuild and restart** in the **Bot created** message.
   - **Build script:** run `powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -BuildGui`.
     Without `-BuildGui`, the script builds only the tests.
   - **Visual Studio or Rider:** configure the **forge** preset again, and build with the **GUI + Console** build preset.
1. Start training.
   - **GUI:** select the agent `MyBot`, and click **Start Training**.
   - **Console:** run `ForgeConsoleTrainer train --agent MyBot`.

### Naming rules

A name has 1 to 32 ASCII letters and digits, and starts with a letter.
It can't be `Example`, which is the template's name.
It also can't match any of the following:

- A folder in `Bots/`.
- The `<Name>Agent` or `<Name>TrainingPlan` folder of any bot, because each of those folders names a CMake target.
- An agent that's already registered.

All of these checks ignore case.

## What you get

For a bot named `MyBot`:

```text
Bots/MyBot/
  CMakeLists.txt
  MyBotAgent/
    CMakeLists.txt
    forge_settings.example.json
    rlbot/
      bot.toml
      device.txt
      loadout.toml
      run.bat
    src/
      MyBotAgent.cpp
      MyBotAgent.h
  MyBotTrainingPlan/
    CMakeLists.txt
    src/
      MyBotTrainingPlan.cpp
      MyBotTrainingPlan.h
```

The agent is named `MyBot`, and it has two stages:

- `mybot-basic-score` trains a new policy to score. Start with this one.
- `mybot-weight-tuning` shows how to vary reward weights
  [by team size](Features/TrainingStages.md#per-team-size-weights-and-targets) and [during training](Features/AdaptiveRewardWeights.md).

The bot trains on RocketSim v3, which [needs Rust to build](Features/SimulationEngines.md#build-v3).

The first time you train the bot, the trainer creates `forge_settings.json` from `forge_settings.example.json`.
ExampleBot's own settings, models, and RLBot executables aren't copied.

## What each part controls

The **agent** is everything needed to play: what the bot observes, what it can do, and its network.
RLBot, benchmarks, and the debug viewer use only the agent.

The **training plan** is how the agent learns.
It holds the bot's [stages](Features/TrainingStages.md), and each stage has its rewards, starting situations, and learner settings.

You usually change the training plan often and the agent rarely.
Every change to C++ code needs a rebuild, and a new `.cpp` file also needs a reconfigure.

### In the training plan

Edit `<Name>TrainingPlan/src/<Name>TrainingPlan.cpp`.
A changed stage trains as a new segment within the same [build](Concepts/ModelVersioning.md).

| To change | Edit |
|---|---|
| Which rewards a stage uses, and their weights | `GetRewardSpecs()` and each stage's `rw_` weights |
| Where episodes start | `GetStateSetters()` and each stage's `sw_` weights |
| When episodes end | `GetTerminalConditions()` |
| Learning rate, entropy, batch sizes, and other learner settings | Each stage's `learnerConfig` and `learningRate` |

Which stages train, in what order, and for how long isn't in the code.
Set it in the training queue, on the GUI's **Training** tab or in `<Name>Agent/forge_settings.json`.

### In the agent

Edit `<Name>Agent/src/<Name>Agent.cpp`.
These settings change what the network reads or does, so start a new build after you change one.
The exception is `useShadowArena`, which only the RLBot runner reads, so you can turn it on for a trained model.

| To change | Edit |
|---|---|
| What the bot observes | `obsBuilderName` |
| What the bot can do | `actionParserName` (`DefaultAction` by default) |
| How often it acts | `tickSkip` and `actionDelay` |
| The largest team size it can play | `maxTeamSize` |
| The game mode it trains and plays | `gameMode` (Soccar by default) |
| The simulator it trains on | `trainingEngineVersion` (3, for RocketSim v3, by default) |
| The network's layers | `policy` and `critic`, and optionally `sharedHead`; see [Choose the network](#choose-the-network) |
| Layer normalization in every network | `addLayerNorm` |
| One critic value per reward instead of one combined value | `criticValueHeads = RocketForge::CriticValueHeads::PerReward`; see [Turn it on](Concepts/CriticNetworks.md#turn-it-on) |
| Whether RLBot reads cars through a simulator kept in step with the game | `useShadowArena`; see [Shadow arena](Features/RLBot.md#shadow-arena) |

## Team sizes

A new bot plays up to 3v3, and its stages train 1v1, 2v2, and 3v3.
Three settings control this, and they have to agree:

| Setting | Where | What it does |
|---|---|---|
| `maxTeamSize` | Agent | The largest team that the bot can play. |
| `weightedTeamSizes` | Training plan | The matchups that a stage trains. None can be larger than `maxTeamSize`. |
| `minAgentTeamSize` | Training plan, in the `StageCompatInfo` passed to `REGISTER_STAGE` | The smallest `maxTeamSize` that an agent needs to use the stage. The GUI and `list stages` leave the stage out for other agents. |

To train fewer sizes, change only `weightedTeamSizes`.
The bot's observation has room for `maxTeamSize` players on each team and fills the missing ones with zeros,
so the same network can train more sizes later.

To change `maxTeamSize` itself, bring the other two in line with it, and start a new build.
The size of the observation changes with `maxTeamSize`, so a trained network no longer fits.

For how the weights work, see [Team sizes](Features/TrainingStages.md#team-sizes) in Training stages.

## Test your bot

Watch your bot early, and check that its rewards do what you expect, before you leave it training for long.

- [Debug and inspect your bot](Debugging.md) shows how to render the bot in the viewer, watch each reward live,
  and find out which rewards drive learning.
- [Training tips](TrainingTips.md) covers network sizes, how many steps to expect, and how to work on a bot from day to day.

## Organize your bot's code

| What you add | Where to put it |
|---|---|
| Rewards | `<Name>TrainingPlan/src/Rewards/` |
| State setters | `<Name>TrainingPlan/src/StateSetters/` |
| A [training add-on](Features/TrainingAddOns.md), such as your own loss or auxiliary task | `<Name>TrainingPlan/src/` |
| A [custom optimizer](Features/CustomOptimizers.md) | `<Name>TrainingPlan/src/` |
| A [custom encoder](Features/CustomEncoders.md) | `<Name>Agent/src/`, with its `.cu` kernels beside it |

The bot's CMake files pick up every `.cpp` and `.h` file under `src/`, but only when CMake configures, so reconfigure after you add one.

Put your classes in a namespace of the bot's own, such as `namespace MyBot`.
All bots are linked into the same programs, and two global classes with the same name collide without an error message.

Before you write a reward, look in `ForgeTraining/RLGym/src/RLGymCPP/Rewards/CommonRewards.h`.
It holds the rewards that all bots share, such as `RLGC::BoostReward`.

## Keep a bot in its own Git repository

RocketForge's `.gitignore` ignores every folder in `Bots/` except `ExampleBot` and `PublicBots`,
so your bot is never part of the RocketForge repository.
To keep its history, give it a repository of its own:

1. In `Bots/<Name>`, create a `.gitignore` file that leaves out training state and binaries:

   ```gitignore
   # Training state and model checkpoints
   */Models/
   */forge_settings.json
   */forge_debug_settings.json

   # RLBot executables and libraries
   */rlbot/*.exe
   */rlbot/*.dll
   ```

   `forge_settings.example.json` stays tracked, so a fresh clone can create its own `forge_settings.json`.
1. In the same folder, run `git init`, commit the files, and push them to any remote.

To use the bot on another machine, clone it into that machine's `Bots/` folder, and then reconfigure and rebuild.

## Create a bot by hand

`create-bot` and **New Bot** do the following steps for you.
Use them only if neither is available.

1. Copy these 12 files from `Bots/ExampleBot` into `Bots/<Name>`, and keep the folder structure:
   - `CMakeLists.txt`
   - In `ExampleAgent/`: `CMakeLists.txt`, `forge_settings.example.json`,
     `rlbot/bot.toml`, `rlbot/device.txt`, `rlbot/loadout.toml`, `rlbot/run.bat`,
     `src/ExampleAgent.cpp`, and `src/ExampleAgent.h`
   - In `ExampleTrainingPlan/`: `CMakeLists.txt`, `src/ExampleTrainingPlan.cpp`, and `src/ExampleTrainingPlan.h`
1. Rename the paths and the text in the files, except the file name `forge_settings.example.json`.
   Make all the replacements in a single pass, so that replaced text isn't replaced again:

   | Replace | With |
   |---|---|
   | `example-agent` | `<Name>` |
   | `ExampleBot` | `<Name>` |
   | `Example` | `<Name>` |
   | `example` | `<name>`, in lowercase |
   | `EXAMPLE` | `<NAME>`, in uppercase |

1. In `<Name>Agent/rlbot/bot.toml`, set `agent_id` to `RocketForge/<Name>` and `name` to `<Name>`.
   They hold the placeholder `RFBot`, which the renaming doesn't change.
1. Reconfigure and rebuild.

## Choose the network

A bot has two main networks.
The *policy* chooses actions, and the *critic* estimates how much reward is still to come, which training uses to judge those actions.

This section describes the networks that a new bot starts with, and then how to change them.
Set both of them in the agent's constructor, in `<Name>Agent/src/<Name>Agent.cpp`.
Start a new build whenever you change a network.
Models that you've already trained keep working, because RLBot and Model Benchmark rebuild each one from the setup saved with it.
The exception is a model trained with the fixed-shape attention encoder that came before encoder plans.
It no longer loads, and the error names `attention_passes`.

### Default networks

The policy and the critic have the same two parts:

- An *encoder* that reads the car, the ball, and the other cars, and summarizes them for the controlled car.
- *Dense layers* that turn the summary into the network's output.

The encoder treats each object on the field as a *token*, which is a list of 160 numbers that describes it.
There's one token for the controlled car, one for the ball, one for each other car, and one for the six big boost pads together.
In each *block* of the encoder, the controlled car's token reads the other tokens and collects what matters from them,
which is called *attention*.
A feed-forward network then processes the result.

```text
Policy: encode the controlled car, ball, other cars, and one token of the six big boost pads into 160-wide vectors
  → three blocks, each a 5-head read followed by a 1024-wide SwiGLU feed-forward network;
    the first reads every token, and the other two only the cars and ball
  → one dense SwiGLU layer with 256 features
  → action scores

Critic: its own encoder of the same tokens into 160-wide vectors
  → two blocks of the same kind as the policy's, the first again reading the pads
  → two dense SwiGLU layers with 256 features each
  → value
```

With 90 actions, the policy has 1,920,730 parameters.
The [goal critic](Concepts/GoalCriticAndReachability.md) shares the critic's encoder and first dense layer, which have 1,300,192 parameters.
The main critic and the goal critic then each have 132,865 parameters of their own, for the second dense layer and the output.

The [critic architecture tests](Internals/CriticArchitectureValidation.md) compared this critic with dense critics, other encoders, larger heads,
and two main critics, and record what it costs in training speed.

### Change the size

To change the dense layers, set `policy.layerSizes` and `critic.layerSizes`.
Each entry in the list is one layer's width.

To change the encoder, edit the plan in the next section.
These measurements help you choose:

- **Number of blocks:** each extra block costs about a tenth of training throughput.
- **Feed-forward width:** widening is cheap, because these layers process only the controlled car's token.
  Going from 640 to 1024 cost 2-4% of training speed.
  Keep it at least four times the encoder's width. The default is 6.4 times.
- **Encoder width:** if you need speed, narrow this first.
- **Attention heads:** use the width divided by 32, so that each head reads 32 channels. A width of 160 gives 5 heads.

For more comparisons, see the [policy sizing measurements](PerformanceTesting.md#actor-size-with-fixed-critics).
RocketForge runs some layers in faster kernels of its own; [Fused layers](PerformanceTesting.md#fused-layers) lists which ones.

### Edit an encoder plan

An *encoder plan* lists the encoder's operations in the order they run.
This is how ExampleBot's constructor sets up its networks:

```cpp
using namespace RocketForge::Entity;
using enum Tokens;

obsBuilderName = "EntityObs";

const TokenInput input{.bigPadTokens = true};

policy.encoder = EncoderPlan{
    .input = input,
    .width = 160,
    .layers = {
        CrossAttention{Self, InputEntitiesAndPads, 5},
        FeedForward{Self, 1024},
        Repeat(2, {CrossAttention{Self, InputEntities, 5}, FeedForward{Self, 1024}}),
        Normalize{Self},
    },
    .readout = {SelfToken{}},
};
policy.layerSizes = {256};

critic.encoder = EncoderPlan{
    .input = input,
    .width = 160,
    .layers = {
        CrossAttention{Self, InputEntitiesAndPads, 5},
        FeedForward{Self, 1024},
        CrossAttention{Self, InputEntities, 5},
        FeedForward{Self, 1024},
        Normalize{Self},
    },
    .readout = {SelfToken{}},
};
critic.layerSizes = {256, 256};
```

The critic's plan is written out in full instead of copied from the policy's, so you can change one without changing the other.

`obsBuilderName = "EntityObs"` selects the observation that both encoders read.
`bigPadTokens` builds the big boost pads' token from that same observation.

Each operation names the tokens that it updates or reads:

| Group | Tokens |
|---|---|
| `Self` | The controlled car, as updated by earlier layers |
| `Field` | The ball and the other cars that are present, as updated by earlier layers |
| `All` | `Self`, `Field`, and any pad tokens |
| `InputEntities` | The original car and ball tokens, before any layer changed them |
| `InputEntitiesAndPads` | `InputEntities` and the pad tokens |

In the default plans, every block reads the original tokens, and only the controlled car's token changes from block to block.

The `readout` list says what the dense layers receive.
Each entry gives one vector of `.width` features, and several entries are joined in the order you list them.

The [encoder examples](../tools/training/entity_encoder/README.md) list every operation and readout, and show two complete plans:
an 18-block transformer and a policy that pools all the tokens.
They also describe the [big boost pads' token](../tools/training/entity_encoder/README.md#give-the-big-pads-one-token).

### Set up both networks at once

Two helpers replace the policy's and the critic's layers in one call.
Call one first, and change individual settings after it.

| Helper | What it sets up | Observation it picks |
|---|---|---|
| `ConfigureEntityEncoder(plan)` | A copy of the plan for each network, followed by four 256-wide dense layers | `EntityObs`, unless the plan reads a layout of your own |
| `ConfigureDenseNetwork()` | Five 256-wide dense layers for each network, and no encoder | `AdvancedObsPadded` |

By default, the two networks share nothing.
To put layers in front of both, pass their widths, such as `ConfigureDenseNetwork({256})`.
`ConfigureEntityEncoder` takes them as its second argument, and then builds one encoder that both networks share.

An observation builder that you set in `obsBuilderName` is always used instead of the helper's.
ExampleBot sets `EntityObs`, so to use `AdvancedObsPadded` in a bot created from it, change or remove that line.

An agent that doesn't set up its networks gets the base `Agent` defaults:
three 256-wide dense layers for each network, behind one shared 256-wide layer, reading `DefaultObsPadded`.

### Choose the hidden activation

The *activation* is the function applied after each hidden layer.
New bots use SwiGLU, through `modelActivationType = RocketForge::ModelActivationType::SWIGLU`.
The base `Agent` defaults to `RELU`.
The choices are `SWIGLU`, `RELU`, `LEAKY_RELU`, `SIGMOID`, and `TANH`, for both attention and dense networks.

- To change the default for every network, set `modelActivationType`.
- To change one network, set `activationType` on `policy`, `critic`, or `sharedHead`.
- To change one `FeedForward` layer in an encoder plan, pass the activation as its third value.
  These layers use SwiGLU unless you do, whatever the network's own activation is.

```cpp
ConfigureEntityEncoder({.width = 192, .readout = {RocketForge::Entity::AttentionPool{RocketForge::Entity::Tokens::All, 6}}});
policy.activationType = RocketForge::ModelActivationType::LEAKY_RELU;
critic.activationType = RocketForge::ModelActivationType::SWIGLU;
```

Here, the policy's dense layers use Leaky ReLU, and the main critic and the goal critic use SwiGLU.

SwiGLU computes two values for each feature, a *gate* and a *value*, and returns `SiLU(gate) * value`.
A layer's width counts the features after gating, so a 256-wide SwiGLU layer computes 512 numbers and returns 256.
That gives it twice the weights of a plain layer of the same width.

The networks' outputs, which are action scores and critic values, never have an activation.

A saved model records its activation.
If you have weights without the saved setup, set the activation that they were trained with.

### Turn layer normalization on or off

`addLayerNorm` adds layer normalization after each dense hidden layer of every network, before the activation.
It's on by default, and no network has a switch of its own.
It doesn't change an encoder plan, whose layers have their own normalization options.

### Write your own encoder

An encoder plan arranges layers that RocketForge provides.
For a layer that it doesn't have, write an encoder class in the agent's folder, register it with `REGISTER_ENCODER`,
and select it with `ConfigureCustomEncoder`.
For more information, see [Custom encoders](Features/CustomEncoders.md).

### Observation layout

You need this section only if you write an observation builder for the entity encoder, or read the observation in an encoder of your own.
The constants are in `RocketForgeInference/EntityObs/EntityObsLayout.h`.

`EntityObs` writes one flat row of floats for each player, with these parts in order:

| Part | Floats | Contents |
|---|---|---|
| Controlled car | 75 | 29 car features from `AdvancedObs`, the 8 previous controls, its velocity in its own frame (3), its speed (1), and 34 boost-pad values |
| Ball | 17 | Position, velocity, and angular velocity (9), position and velocity relative to the controlled car in that car's frame (6), distance (1), and relative speed (1) |
| Other cars | 43 for each slot | 29 car features from `AdvancedObs`, relative position and velocity in the controlled car's frame (6), a teammate flag (1), the car's forward and up directions in the controlled car's frame (6), and distance (1) |
| Presence | 1 for each slot | 1 if the slot holds a car, else 0 |

The layout follows these rules:

- There are `maxTeamSize - 1` teammate slots, followed by `maxTeamSize` opponent slots.
  With a `maxTeamSize` of 3, that's 5 slots, and the row has 75 + 17 + 5 × 43 + 5 = 312 floats.
- An empty slot and its presence value are all zeros.
- The ball has no presence value, because it's always there.
- Positions and directions are turned around for the orange team, so both teams observe the field in the same way.
- Boost-pad values follow the same rule. In Hoops, there are 20 values followed by 14 zeros.
- Positions, velocities, and angular velocities use the same scales as `AdvancedObs`.

With an encoder plan, observation standardization rescales the controlled car and the ball only.
The other cars keep their fixed scales, so that it doesn't matter which slot a car is in.
The scaling stays the same for a whole iteration, and each checkpoint saves it for playing.
Standardization can't be combined with `bigPadTokens`, which the default networks use.

### Car order and demolished cars

The padded observation builders, `EntityObs`, `AdvancedObsPadded`, and `DefaultObsPadded`, treat other cars in two particular ways.
A bot from the first release keeps the earlier behavior; see [Behavior versions](Concepts/BehaviorVersions.md).

**Car order is random.**
When an episode starts, each player gets a random order for each team's slots, empty ones included, and keeps it until the episode ends.
A dense network has separate weights for each slot.
With a fixed order, it learns things that are true only of the position, such as which slot is empty in 2v2.
Keeping one order for a whole episode makes the bot play consistently, and adds less noise to training than a new order on every step.
Attention treats the cars as a set, so the order makes no difference to it.

**Demolished cars are blanked.**
A demolished car's features are zero, except its demolished flag, which holds the respawn timer scaled from 1 down to 0.
Another car also keeps its presence value and teammate flag.
The controlled car's own features are blanked in the same way, but not its previous controls or the boost pads.

If you subclass `AdvancedObsPadded` or `DefaultObsPadded` and override `Reset`, call the base `Reset`, which draws the new order.

### Custom inference models

You need this section only for an agent whose policy isn't a RocketForge network, such as packaged TorchScript weights.
The agents in `Bots/PublicBots` are working examples.

1. Override `Agent::MakeInferenceNetworks`, and return a `std::unique_ptr<RocketForge::NetworkSet>`.
   Use the `NetworkSet` constructor that takes ownership of an optional shared head and the policy.
1. If your `RocketForge::Model` has a forward pass of its own, override `ForwardTrunk` and `ForwardHead`.
   Together they must give the same result as `Forward`.
   The PublicBots agents return the action scores from the trunk, and their head passes them through unchanged.
1. If a version snapshot needs an independent copy of the model, override `MakeClone`.
