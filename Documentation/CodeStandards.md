# RocketForge code standards

All code in RocketForge follows these standards.

**How to use this page.**
Read the [rule index](#rule-index) first: it lists every rule in one line, with a key such as `SPACE-1`.
Then read the sections for the kind of code you're changing; you don't need the whole page for a small change.
The [design rules](#design) come first: they decide where code goes and how parts fit together, before any of the style rules apply.
Reviews cite rules by key, so "SPACE-2" points the author at the exact rule.

## Rule index

| Key | Rule |
|---|---|
| **Design** | [Design](#design) |
| DESIGN-1 | One job, one place: extend the code that already does a job instead of adding a second path. |
| DESIGN-2 | A feature hides inside its own object; the rest of the code knows it through an interface, not branches on its flag. |
| DESIGN-3 | Owners do their own work: a component updates, saves, and computes losses for its own state; callers ask, they don't reach in. |
| DESIGN-4 | Separate owning state from deciding when work runs; write the concrete class first and extract an interface at the second implementation. |
| DESIGN-5 | Choose behavior by settings and declared needs, not type checks; validate settings early and fail with the reason. |
| DESIGN-6 | Settings belong to their owner; an optional feature's settings are an optional member, unset until the owner resolves them. |
| DESIGN-7 | Saving and loading go through the storage services; anything stored by type name uses `RLGC::StableTypeName`. |
| DESIGN-8 | Old save formats are handled at the edge: a format change adds a save-converter step and raises the dev revision, and readers read only the current format. |
| DESIGN-9 | Dependencies point one way; put code in the lowest library every user links, and split libraries only where executables need different parts. |
| DESIGN-10 | Hot paths take batches, keep shapes and memory fixed, and keep device differences at one boundary. |
| DESIGN-11 | Leave room for a likely extension; don't build for a feature that hasn't arrived. |
| DESIGN-12 | Remove an option that adds logic in many places and is rarely used, unless keeping it is cheap or users experiment with it. |
| DESIGN-13 | Adopt clear speed-ups without proof; measure first only a large speed-only change whose gain is unclear. |
| DESIGN-14 | Nothing changes training behavior silently: a change to defaults or results is on purpose and documented. |
| DESIGN-15 | A change that breaks bots keeps the old behavior as a `V1` class where it can, and tells only the bots that use what changed. |
| **Naming** | [Naming conventions](#naming-conventions) |
| NAME-1 | Classes, structs, methods, and free functions use PascalCase. |
| NAME-2 | Variables use camelCase, with descriptive names; short math names only with notation commented at first use. |
| NAME-3 | Private and cached members start with `_`; Qt classes can use `m_`, one prefix per class. |
| NAME-4 | Constants inside namespaces use UPPER_SNAKE_CASE. |
| NAME-5 | Registered agent and stage names are kebab-case string literals. |
| **Namespaces** | [Namespaces](#namespaces) |
| NS-1 | No `using namespace` in headers. |
| NS-2 | In `.cpp` files, use `using namespace` for common namespaces; keep a prefix only where it tells the reader something. |
| NS-3 | Keep `std::` on generic names such as `move`, `min`, `max`, `abs`, `sqrt`, and `swap`. |
| NS-4 | Qualify a definition of a symbol declared in another namespace. |
| **Files** | [File and folder organization](#file-and-folder-organization) |
| FILE-1 | Name a header after its primary class; group files by responsibility. |
| FILE-2 | A feature of three or more files gets a subfolder named after the feature; `.h` and `.cpp` pairs stay at the `src/` root. |
| FILE-3 | Libraries split headers into `public/` and `private/`. |
| FILE-4 | Use `#pragma once`. |
| **Memory** | [Memory management](#memory-management) |
| MEM-1 | `std::unique_ptr` owns; raw pointers never own. |
| MEM-2 | `std::vector` for dynamic sizes; raw arrays only for compile-time sizes. |
| **Parameters** | [Function parameters](#function-parameters) |
| PARAM-1 | Up to four parameters stay on one line; more, or a line past the limit, put one parameter per line. |
| PARAM-2 | A wrapped signature or call closes with `)` on its own line, so `) {` marks where the body starts. |
| PARAM-3 | A wrapped constructor initializer list is indented two levels, one initializer per line. |
| PARAM-4 | No bare literal arguments whose meaning the function name doesn't show; name them. |
| PARAM-5 | Consider a config struct for long parameter lists with several defaults. |
| **Types** | [Type declarations with `auto`](#type-declarations-with-auto) |
| AUTO-1 | Spell out short, obvious types; use `auto` only for long or hard-to-read types. |
| **Errors** | [Error handling and logging](#error-handling-and-logging) |
| ERR-1 | Use `RG_LOG`, `RG_ERR_CLOSE`, `RG_ASSERT`, and `RG_REWARD_LOG`, not custom error paths. |
| ERR-2 | `RG_ERR_CLOSE` only for unrecoverable states; `RG_ASSERT` for internal checks. |
| **Comments** | [Comments and documentation](#comments-and-documentation) |
| CMT-1 | Comment only the non-obvious: a why, an invariant, or outside context. |
| CMT-2 | Let names do the work first. |
| CMT-3 | Keep comments brief, and big blocks inside functions rare. |
| CMT-4 | Write for the code as it will be read later, not for the change that added it. |
| CMT-5 | Break multi-line text at sentence or clause boundaries, not at a fixed width. |
| CMT-6 | In a long function that drives a core loop, a short comment marks each core step, even where the call explains itself. |
| CMT-7 | Give each group of logic that takes time to parse a short comment saying what it does or why. |
| HDR-1 | Headers use `/** */` above what they describe, never inline after it. |
| HDR-2 | One-line `/** */` when it fits; otherwise the multi-line `/** * ... */` form; close with `*/`, never `**/`. |
| HDR-3 | Give each public function a contract comment unless its name and types say everything a caller needs. |
| HDR-4 | Section separators can group members in a large header; `// NOTE:` marks invariants and warnings. |
| SRC-1 | `.cpp` files use `//` comments; section headers are fine in long functions. |
| SRC-2 | A port of Python code links to the original. |
| **Layout** | [Logic](#logic) |
| SPACE-1 | Blank lines separate different steps of logic; lines doing the same job stay together, however many there are. |
| SPACE-2 | A blank line above a comment that introduces a block; a comment never touches the statement above it. |
| SPACE-3 | A blank line between a setup group and the logic that uses it. |
| SPACE-4 | A blank line before and after a multi-line `if`, `for`, `while`, `switch`, or `try` block among other statements. |
| SPACE-5 | A blank line before a `return` that concludes a computation. |
| SPACE-6 | A blank line between function definitions. |
| SPACE-7 | In a class body, a declaration over several lines has a blank line above and below it; single-line declarations without comments can sit together. |
| SPACE-8 | A blank line between class members that each carry a comment. |
| SPACE-9 | One blank line is the unit; never two in a row. |
| SPACE-10 | GUI setup separates construction, configuration, layout, and signal wiring. |
| STMT-1 | One statement per line; the statement under an `if`, `for`, or `while` goes on the next line. |
| STMT-2 | One-line function bodies only for single-statement members defined in their class. |
| LEN-1 | Lines can be up to 140 columns; a statement that fits stays on one line. |
| **Tests** | [Tests](#tests) |
| TEST-1 | Name tests `TEST(<Unit>, <Behavior>)`. |
| TEST-2 | Skip only for a missing environment or an opt-in run, with the `ROCKETFORGE_REQUIRE_*` macros. |
| TEST-3 | Never write to a fixed temp path; use `RocketForgeTests::TestTempDir(label)`. |
| TEST-4 | Prefer `ASSERT_NEAR` for new floating-point checks; return values from helpers and assert in the test. |
| TEST-5 | Several cases of one function make one table-driven test with `SCOPED_TRACE`. |
| TEST-6 | List each new test file in `ForgeTrainingTests/CMakeLists.txt`. |
| **Tooling** | [Formatting](#formatting-with-clang-format), [Macros](#macros-and-registry), [CMake](#cmake-conventions) |
| FMT-1 | Format only the code you write or change, never a whole existing file. |
| FMT-2 | Align by hand only inside `// clang-format off` and `// clang-format on`. |
| REG-1 | Register agents and stages above their constructors, in the `.cpp` file. |
| CMAKE-1 | Modules use C++20, set `LINKER_LANGUAGE CXX`, and collect sources with `GLOB_RECURSE`. |
| CMAKE-2 | Configure through the presets; pick targets through the build presets. |

## Design

These rules decide where code lives and how its parts depend on each other.
They come from rebuilding the learner, and they apply to every library.
Weigh each against what following it costs; when a change has to break one, say why in the change.

**DESIGN-1. One job, one place.**
Each job has one implementation that every caller uses.
Before adding a path, find where the job already lives and extend it;
a caller's special need sits on top of the shared mechanism, not beside it.
Examples: inferring a policy, playing a match, rotating opponents, writing a file atomically, running GAE.

**DESIGN-2. A feature hides inside its own object.**
The rest of the framework knows a feature through an interface, not through branches on its flag spread across files.
A base interface stays unaware of the features built on it; the feature lives in its own subclass or component.
Example: the decomposed critic is one `Critic` implementation; the advantage stage and the update ask the critic for its streams and loss instead of checking for it.

**DESIGN-3. Owners do their own work; callers delegate.**
When a component's state needs updating, saving, or turning into a loss, the component does it.
A model applies its own input statistics, a critic builds its own targets and loss, and a model declares the role of each of its parameters for optimizer selection.

**DESIGN-4. Separate owning from driving.**
One object owns data and state; another decides when work happens.
The network set owns the networks, the critic owns targets and loss, and the algorithm schedules training and steps the optimizers.
An add-on that rides on an algorithm's update is a component the algorithm asks for a loss term or a hook, not an algorithm of its own.
Write the concrete class first; extract a virtual interface when a second implementation arrives.

**DESIGN-5. Choose behavior by settings and declared needs, not type checks.**
A code path is picked by a setting, which a component can set automatically, not by testing what kind of component it is.
Components state what they require and fail clearly when it's missing.
Validate the effective settings before work starts, with the same checks the code that builds the objects uses,
and keep hardware capability checks with device selection.

**DESIGN-6. Settings belong to their owner.**
A config struct holds only what its owner uses.
An optional feature's settings are an optional member that is absent when the feature is off, so nothing is stored for a feature a stage doesn't use.
A setting whose default depends on another choice stays unset until its owner resolves it, so the order settings are written in never matters.
Settings serialize through `RocketForge::JsonArchive`, one `Serialize` per type.

**DESIGN-7. Storage is a core service.**
Saving, loading, and compatibility records go through the shared storage code; a library builds its small stores on it.
Anything stored or compared by type name uses `RLGC::StableTypeName`, never a raw `typeid` name, so it matches on Windows and Linux.

**DESIGN-8. Old save formats are handled at the edge.**
A change to a saved format adds a step to the save converter (`ForgeTraining/src/SaveConverter/`, run by ForgeGUI and `ForgeConsoleTrainer upgrade-saves`) and raises the format's dev revision in `SaveFormat.h`;
readers then read only the current format, with no fallback branches for old ones.
Raise it only when a build would misread an older save, because every development folder then needs converting again.

The format number counts public releases.
The first release's saves are format 1, and the second's are format 2.
While the next format is in development, its saves are marked `3-dev.N`.
To release a format, drop its `devRevision`, convert the tracked public bots, and run `python tools/build/check_release.py`, which fails while the format is still a dev one.
Development folders then need `upgrade-saves` once more, which only marks them as released.
The first change after a release starts the next format at `.devRevision = 1`.
Steps that only development saves needed can be deleted after no such folder is left.

Settings files are the exception: they travel outside any Models folder, so they migrate as they are read.

**DESIGN-9. Dependencies point one way, and code lives where all its users can reach it.**
Put code in the lowest library that every user links, RLBot included, without making a lower library include a higher one.
Split a library only where executables need different pieces,
and cut a dependency when it's cheap to cut or costly to keep, not as a large task for little gain.

**DESIGN-10. Hot paths take batches and keep their shapes.**
Interfaces on the hot path take batched tensors, so a virtual call costs once per batch, not once per player per step;
where a per-item form is clearly simpler and cheap, use it.
Keep the same shapes in the same memory from step to step, so the work can be captured in CUDA graphs:
values that change between replays live in tensors, nothing reads back to the CPU, and buffers are reused in place.
Don't strain to make something graph-safe where that is hard; a feature that can't be declares it and runs on the plain path.
CPU and GPU use the same data layout, and the device split sits at one boundary rather than in branches through every function.

**DESIGN-11. Leave room; don't build ahead.**
Shape code so a likely extension is straightforward later, without implementing it now.
A planned feature gets its place in the code when it arrives.

**DESIGN-12. Simpler beats rarely used, but keep what people experiment with.**
An option that adds logic in many places and is seldom used is a candidate for removal.
Keep it when keeping it is cheap, or when it supports experiments users run.

**DESIGN-13. Measure only when the gain is unclear.**
Clear speed-ups go in without a benchmark.
A large restructure made only for speed, whose gain isn't clear, is measured first:
one change at a time, on the same machine, against a trained policy rather than a fresh one.

**DESIGN-14. No silent changes to training behavior.**
Moving or cleaning up code must not change how a bot learns.
When a change alters defaults, results, or saved names on purpose, say so in the change,
update the docs that describe it, and check it with an exact comparison (the golden tests) where one exists.
Reward, stage, and agent names feed each segment's setup hash, so renaming one is such a change.

**DESIGN-15. A breaking change tells the bots it reaches.**
Bots live in their own repositories, so their authors don't see RocketForge's changes.
From the second public release on, a change to something released that bots use comes with a message on the thing that changed, so a bot that doesn't use it hears nothing:

- **Changed behavior:** the new version keeps the name, and the old one stays as a class of its own that ends in its version, such as `DefaultActionV1`.
  A bot that would move to the new behavior gets a message, in the build or in the training log, that names the old class.
  [Behavior versions](Concepts/BehaviorVersions.md) keep existing models on what they trained with.
- **Renamed code:** the old name stays for one release as a `[[deprecated("...")]]` alias that names the new one.
- **Removed code:** where the language allows it, using it stops the build with a message that says what to use instead.

A change that can't carry a message, such as a hook with new parameters, goes in the release's upgrade guide, as every breaking change does.

## Naming conventions

### Classes and structs

**NAME-1.** Use PascalCase for all class and struct names, and for all methods and free functions.

```cpp
class Reward { ... };
struct GameState { ... };
class DefaultObsPadded : public DefaultObs { ... };

virtual float GetReward(const Player& player, const GameState& state, bool isFinal);
virtual void Reset(const GameState& initialState);
int GetActionAmount();
```

### Variables

**NAME-2.** Use camelCase for instance variables and local variables.

```cpp
bool goalScored;
std::string agentName;
int maxTeamSize;
```

Prefer descriptive variable names over abbreviations.
Single-letter or heavily abbreviated names are acceptable only for advanced math,
where the notation is conventional and is commented at first use.

```cpp
// Good
float normalizedWeight = teamResult.weight / totalWeight;
int playerIndex = 0;
std::vector<float> stepRewards = reward->GetAllRewards(state, isFinal);

// Avoid
float w = teamResult.weight / totalWeight;
int pi = 0;
auto vals = reward->GetAllRewards(state, isFinal);
```

For a mathematical variable, add a comment that defines the notation where the variable is first used:

```cpp
// G₀ = discounted return from episode start: G₀ = Σ(γ^t · r_t) for t = 0..T-1.
std::vector<float> sumG0(numRewards, 0.f);
```

**NAME-3.** Give private and cached members a leading underscore.

```cpp
std::string _cachedName;
Arena* _lastArena;
```

**Exception for Qt classes:** classes that derive from `QObject`, and most other Qt types,
can use the `m_` prefix instead.
The prefix matches Qt's own conventions, the existing `ForgeGUI/` code,
and the `m_thread`, `m_worker`, and `m_widget` patterns throughout the Qt documentation.
Within a single class, pick one prefix and use it consistently.

```cpp
class TrainingWorker : public QObject {
    Q_OBJECT
    QThread* m_thread = nullptr;
    AnalysisWorker* m_worker = nullptr;
};
```

### Constants

**NAME-4.** Use UPPER_SNAKE_CASE for constants inside namespaces.

```cpp
namespace CommonValues {
    constexpr float SIDE_WALL_X = 4096;
    constexpr float BACK_WALL_Y = 5120;
    constexpr int BOOST_LOCATIONS_AMOUNT = 34;
}
```

### Agent and stage registry names

**NAME-5.** Use kebab-case string literals for the agent and stage names that you register with the macro system.

```cpp
REGISTER_AGENT("example-agent", ExampleTrainingAgent)
REGISTER_STAGE("example-basic-score", ExampleTrainingStage_BasicScore, exampleCompatInfo)
```

## Namespaces

| Namespace | Purpose |
|-----------|---------|
| `RLGC` | Game environment abstractions, such as `GameState`, `Reward`, and `ObsBuilder`. |
| `RocketForge` | The PPO learner, such as `Learner`, `InferUnit`, and `Model`, and the orchestration layer, such as `TrainingStage`, the CLI, and the registry. |

**NS-1.** Don't use `using namespace` in header files.

**NS-2.** In `.cpp` files, prefer `using namespace` directives at the top of the file for commonly used namespaces,
rather than repeating the prefix on every symbol.
A namespace prefix exists to disambiguate, or to show where a symbol comes from;
when it does neither, the prefix is clutter.

```cpp
// MyTrainer.cpp

using namespace std;
using namespace RLGC;
using namespace RocketForge;

// Good — the prefixes don't add information at this point.
vector<WeightedReward> rewards = stage->GetRewards();
unique_ptr<ObsBuilder> obsBuilder(stage->agent->MakeObsBuilder());

// Avoid — std:: and RLGC:: are noise here.
std::vector<RLGC::WeightedReward> rewards = stage->GetRewards();
std::unique_ptr<RLGC::ObsBuilder> obsBuilder(stage->agent->MakeObsBuilder());
```

Keep an explicit prefix when it helps a reader.
Most often, that's when the symbol comes from a less common namespace,
or when two libraries share a name and the reader benefits from knowing which one is in use.

```cpp
// Good — the prefix tells the reader at a glance which library this comes from.
nlohmann::json j = result;
RocketSim::Arena* arena = RocketSim::Arena::Create(stage->agent->gameMode);
torch::Tensor logits = torch::zeros({1, numActions});
```

**NS-3.** Keep the prefix on symbols whose unqualified name is too generic for a reader to tell what they do at a glance,
such as `move`, `min`, `max`, `abs`, `sqrt`, and `swap`.
`std::move(x)` is unambiguous,
but a bare `move(x)` could mean several things,
and it can even resolve silently to a member function from a Qt base class, such as `QWidget::move(QPoint)`.

```cpp
// Good — std:: makes intent obvious and avoids hidden member-function shadowing.
m_result = std::move(result);
const float clamped = std::min(value, ZERO_GUARD);

// Avoid — what `move` is this? Reader has to scan upward to find the using directive
// and check for collisions with member functions.
m_result = move(result);
const float clamped = min(value, ZERO_GUARD);
```

**NS-4.** A function definition for a symbol declared in another namespace must still be qualified at the definition site,
regardless of any `using namespace` directives:

```cpp
// Good
void RocketForge::to_json(nlohmann::json& j, const RewardImpactEntry& entry) { ... }
```

## File and folder organization

**FILE-1.** Name each header file exactly after its primary class.

```
GameState.h      →  class GameState
Reward.h         →  class Reward
ActionParser.h   →  class ActionParser
```

Group files by responsibility, not by type:

```
RLGymCPP/
├── ActionParsers/
├── Gamestates/
├── ObsBuilders/
├── Rewards/
├── StateSetters/
└── TerminalConditions/
```

**FILE-2.** When a feature spans three or more files, put them together in a named subfolder under `src/`.
Before you create a subfolder, check whether an existing subfolder is already a natural home for the files.
Name folders after the feature, not the file type.
Two-file pairs, one `.h` and one `.cpp`, stay at the `src/` root.

```
RocketForge/ForgeTraining/src/
├── Settings/           ← ForgeSettings + validation + JSON serialization
├── Storage/            ← BuildStorage + ImportedModelStorage
├── StaticOpponents/    ← all StaticOpponentSelection* files
├── StageQueue/         ← StageQueueRunner + StageQueueSignals
├── RewardAnalysis/     ← RewardAnalysis + RewardAnalysisJson
└── TrainingSetup/      ← snapshot, comparison, version management
```

**FILE-3.** For a library that exposes headers to other libraries,
put the public headers in a `public/` subdirectory and the implementation files in `private/`.

**FILE-4.** Use `#pragma once` in all headers, not `#ifndef` guards.

## Memory management

**MEM-1.** Use `std::unique_ptr` for ownership, and transfer ownership with `std::move()`.
Use raw pointers only for non-owning references.

```cpp
std::unique_ptr<Agent> Clone() const override {
    return std::make_unique<ExampleTrainingAgent>(*this);
}

std::unique_ptr<Agent> agent = RocketForgeTraining::CreateAgent(agentName);

if (!agent)
    return 1;

SomeFunction(std::move(agent));

Arena* lastArena = nullptr;  // not owned; set externally
```

**MEM-2.** Use `std::vector` for collections of dynamic or unknown size.
Raw arrays are acceptable for collections whose size is a compile-time constant.

```cpp
std::vector<Player> players;         // dynamic
std::vector<float> rewards;          // dynamic
float boostLocations[BOOST_AMOUNT];  // known constant size — raw array is fine
```

## Function parameters

**PARAM-1.** Split a function's parameters across multiple lines only when it has more than four parameters,
or when the line exceeds the [line length](#line-length).
Keep four or fewer parameters on a single line.
When the parameters are split, put one parameter per line.

```cpp
// Good — 2 params, single line
void Reset(Arena* arena, const GameState& state);

// Good — 4+ params, split across lines
TeamSizeImpactResult RunTeamSizeAnalysis(
    TrainingStage* stage,
    RocketForge::InferUnit& inferUnit,
    int teamSizeA,
    int teamSizeB,
    int numTimesteps,
    float gaeGamma,
    const std::function<void(int, int)>& progressCallback
);
```

**PARAM-2.** When the parameters are split, the closing parenthesis goes on its own line, back at the function's indent.
In a definition, the opening brace follows it, so the line `) {` (or `) const {`) marks where the signature ends and the body begins.
Without it, the last parameter and the first statement sit at the same indent and read as one block.
Calls split across lines close the same way.

```cpp
// Avoid — the body starts at the same indent as the parameters
RewardStreams DecomposedCritic::Streams(
	RolloutTrajectory& steps,
	const RolloutTensors& tensors,
	Report& report) const {
	auto headRewards = tensors.headRewards;

// Good — the closing line separates the signature from the body
RewardStreams DecomposedCritic::Streams(
	RolloutTrajectory& steps,
	const RolloutTensors& tensors,
	Report& report
) const {
	auto headRewards = tensors.headRewards;
```

**PARAM-3.** A constructor whose initializer list doesn't fit on the signature's line puts the list on the next line, indented two levels,
with one initializer per line when they don't fit on one,
so the body, one level in, stands apart from it:

```cpp
Critic::Critic(NetworkSet& networks, const LearnerConfig& config) :
		_networks(networks),
		_config(config),
		_needs(CriticNeeds::FromConfig(config, networks.Critic()->config.numOutputs)) {
	...
}
```

**PARAM-4.** Avoid literal values in function call arguments when the function name alone doesn't reveal their meaning,
especially booleans.
Use a named variable or constant instead.

```cpp
// Avoid — what does 'true' mean here?
RocketForge::InferUnit inferUnit(obsBuilder, obsSize, parser, head, policy, path, true);

// Good — intent is clear
const bool useGPU = true;
RocketForge::InferUnit inferUnit(obsBuilder, obsSize, parser, head, policy, path, useGPU);
```

**PARAM-5.** For a function with more than four parameters and several default values,
consider a config struct to simplify the call sites.

## Type declarations with `auto`

**AUTO-1.** Don't use `auto` for a variable declaration unless the type is long or hard to read.
When the type is short and obvious, spell it out:
it aids readability without adding meaningful length.

```cpp
// Good — type is short and clear
std::vector<float> stepRewards = reward->GetAllRewards(state, isFinal);
RLGC::WeightedReward& weightedReward = weightedRewards[rewardIndex];
const RLGC::GameState& currentState  = envSet.state.gameStates[0];

// Good — auto is appropriate when the type is verbose
auto obsBuilder = std::unique_ptr<RLGC::ObsBuilder>(stage->agent->MakeObsBuilder());

// Avoid — type is short, auto hides it
auto vals = reward->GetAllRewards(state, isFinal);
auto& wr  = weightedRewards[i];
```

## Error handling and logging

**ERR-1.** Use the provided macros instead of writing custom error paths.

```cpp
// General logging
RG_LOG("Training started for agent: " << agentName);

// Fatal error — logs and throws
RG_ERR_CLOSE("Arena boost pad count mismatch: " << actual << "/" << expected);

// Internal invariant — disabled in RG_UNSAFE builds
RG_ASSERT(size[1] == newRow.size());

// Conditional debug logging tied to a reward's debug flag
RG_REWARD_LOG(rewardPtr, "Ball touched this step");
```

**ERR-2.** Use `RG_ERR_CLOSE` only for states that are truly unrecoverable.
For internal checks, prefer `RG_ASSERT`.

## Comments and documentation

Comments matter, but be **selective**.
A comment earns its place when it tells the reader something that the code can't quickly tell them itself.
Comments also cost attention.
Each one pulls the eye and adds to the work of scanning a block,
and too many bury the few that carry weight.
Aim for fewer, sharper comments: not none, and not one per line.

- **CMT-1. Explain the non-obvious, and only that:** a non-obvious *why*, a hidden invariant, or some external context.
  When logic needs context, supply the missing context,
  and don't also restate what the code already makes plain.
  Pairing the obvious with the non-obvious hides the part worth reading.
- **CMT-2. Let names do the work first.**
  A descriptive variable or function name often removes the need for a comment.
  Add a comment when the name can't carry the meaning,
  for example when an important variable is buried among many others and a short label helps the reader find it.
- **CMT-3. Keep it brief, and spend big blocks carefully.**
  State the non-obvious thing in as few words as it takes.
  A multi-line block in the middle of a function draws strong attention;
  add one only when the insight justifies the interruption.
- **CMT-4. Write for the code's context, not for the change that you're making.**
  A comment describes the code as it's read for the rest of its life,
  not the task, bug, feature, or ticket that prompted your edit.
  In otherwise generic code, a comment that names the specific scenario, caller, or stage that you were working on
  reads as a note about the diff, and it quickly becomes stale and misleading.
  Match the comment's altitude to the surrounding code,
  and refer to a specific scenario only when the code itself is specific to it.
- **CMT-5. Break lines where the sentence breaks.**
  See [Line breaks in multi-line text](#line-breaks-in-multi-line-text).
- **CMT-6. Mark the core steps of a long driving function.**
  In a long function that drives a core loop, such as a training iteration, give each core step a short comment,
  even where the call already says what it does.
  The comments let a reader see the loop's steps at a glance, apart from the preparation and bookkeeping around them.
  Where side logic buries the steps, move it into a named helper first.
- **CMT-7. Summarize logic that takes time to parse.**
  Put a short comment, usually one line, above a group of lines that a beginner or intermediate C++ programmer would have to work through,
  even if a careful reader could get the meaning from the code.
  Typical cases are bit operations, index and rounding arithmetic, tensor reshaping, and conditions that combine several checks.
  Say what the group achieves or why it's there, not how the C++ features in it work.
  For code that fills a table or computes indices, a small worked example often says more than a description.
  Lines that already read plainly still get no comment (CMT-1).

```cpp
// Avoid — narrates the obvious; the loop already reads this way
// Iterate the pads and copy each active flag into the observation
for (int i = 0; i < padCount; i++)
    obs[i] = pads[i].isActive;

// Good — no comment; nothing here is unclear
for (int i = 0; i < padCount; i++)
    obs[i] = pads[i].isActive;

// Good — one line of the non-obvious *why*, nothing more
// RLBot orders pads differently from ours, so remap before indexing.
```

```cpp
// A long function that runs one training iteration.

// Good — CMT-6: each core step is marked, so the loop reads as its steps
// Collect: step every arena T times and fill the rollout grid.
CollectedRollout rollout = _stepJob.Collect(report);

// Advantages: value the rollout and compute GAE targets.
const AdvantageResult advantages = _advantages.Run(rollout, report);

// Update: train the policy and critics on this iteration's rows.
_algorithm->Learn(rollout, advantages, report);
```

```cpp
// A generic clamp in a shared reward base class.

// Avoid — the comment is about the author's task, not this generic code.
// Clamp so the late-stage aerial reward in my bot doesn't spike when the ball is on the wall.
value = std::clamp(value, -maxReward, maxReward);

// Good — describes what this code does at its own altitude; no comment needed if the name says it.
value = std::clamp(value, -maxReward, maxReward);
```

```cpp
// Avoid — CMT-7: no comment, so the reader has to decode the bit operations
const int64_t slice = std::popcount(usedSlots & ((uint32_t{1} << slot) - 1));

// Avoid — teaches the C++ instead of saying what the line is for
// (1 << slot) - 1 has a 1 in every bit below slot, so the & keeps only the lower used slots, and popcount counts them.
const int64_t slice = std::popcount(usedSlots & ((uint32_t{1} << slot) - 1));

// Good — one line says what the result means
// The slot's slice number is how many used slots are below it.
const int64_t slice = std::popcount(usedSlots & ((uint32_t{1} << slot) - 1));
```

### Line breaks in multi-line text

**CMT-5.** When a comment spans several lines, break it at **meaning boundaries**, not at a fixed column.
Filling every line to the same width is what a word-wrap algorithm does:
it routinely cuts a sentence one word before a comma,
or splits a phrase that the eye expects to read as a unit.

Break at the end of a sentence,
or at a clause boundary that the punctuation already marks:
after a comma, colon, or dash, or before a conjunction that starts a new clause.
Keep short parenthetical or bracketed groups whole on one line.
A line that ends up noticeably shorter than the one above it is fine,
because each line is then a self-contained thought.

```cpp
// Avoid — wrapped to a target width; the second line ends one word before its comma
// Poll for pending work (or a stop request) for up to idle_spin_. Returns
// true when either arrived while spinning, false on timeout or when
// spinning is disabled (idle_spin_ == 0).

// Good — one line per clause
// Poll for pending work (or a stop request) for up to idle_spin_.
// Returns true when either arrived while spinning,
// false on timeout or when spinning is disabled (idle_spin_ == 0).

// Also good — one line per sentence
// Poll for pending work (or a stop request) for up to idle_spin_.
// Returns true when either arrived while spinning, false on timeout or when spinning is disabled (idle_spin_ == 0).
```

This rule applies to all multi-line prose in the project, not only to code comments:
`/** */` blocks, commit messages, and Markdown documentation follow it too.
When a single clause is so wide that the reader has to scan back to find where the next one starts,
split it at the next natural boundary inside the clause.

### Header files

**HDR-1.** Use `/** */` block comments in header files.
Always put a block comment **above** what it describes,
never inline after a declaration on the same line.
Comments that explain a class or field are encouraged, but keep them concise.

```cpp
/** mean(|G0_per_player|): gross magnitude — non-zero for ZeroSum rewards. */
float meanAbsDiscountedReturn = 0.f;

// Avoid — inline placement
float meanAbsDiscountedReturn = 0.f; /** mean(|G0_per_player|) */
```

**HDR-2.** If the comment fits on one line, keep it on one line.
If it's too long, use the multi-line `/** * ... */` format;
don't wrap text inside single-line `/** */` delimiters.
Close every block comment with `*/`, never `**/`.

```cpp
// Avoid — text wraps inside single-line delimiters
/** Constructs a temporary stage instance to read its weightedTeamSizes without starting training.
    Returns an empty vector if the stage is not registered. */

// Good — short enough for one line
/** Constructs a temporary stage to read weightedTeamSizes. Returns empty if the stage is unregistered. */

// Good — too long for one line, use multi-line format instead
/**
 * Constructs a temporary stage instance to read its weightedTeamSizes without starting training.
 * Returns an empty vector if the stage is not registered.
 */
```

**HDR-3.** Give each public function a contract comment unless its name and types already say everything a caller needs:
what it requires, what it returns in edge cases, what it throws, and when it can be called.
Skip plain accessors, constructors that only store their arguments, and overrides of a documented base method.
A comment that restates the name ("Returns the device.") is noise.

```cpp
/** Returns nullptr when no registered model has this name. */
RocketForge::Model* Find(std::string_view name) const;

/** Frees every optimizer, so ResetOptimizers or Load must run before the next step. */
void ReleaseOptimizerState();
```

**HDR-4.** To group related members in a large header, use section separators.
Use `// NOTE:` for non-obvious invariants and warnings.

```cpp
/**************** Reward Weights ****************/
float rw_touchBall;
float rw_velocityToBall;

/**************** State Setter Weights ****************/
float sw_standard;
float sw_random;

// NOTE: Could be null if no arena has been stepped yet
Arena* lastArena = nullptr;
```

### Source files

**SRC-1.** Use `//` line comments in `.cpp` files.
In a long or complex function, `//` section headers are acceptable to orient the reader:

```cpp
float ComputeReward(...) {
    // Align velocity toward ball
    float velAlignment = ...;

    // Penalize aerial inactivity
    float airPenalty = ...;

    return velAlignment + airPenalty;
}
```

**SRC-2.** When you port a class or function from a Python original, add a URL reference to the original:

```cpp
// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/gamestates/game_state.py
struct GameState { ... };
```

## Logic

### Readability

Blank lines show the reader where one step ends and the next begins.
They are for grouping, not for breaking up length:
a gap between two lines that do the same job tells the reader something changed when nothing did.

**SPACE-1.** Separate different steps of logic with one blank line:
a group of declarations, the computation that uses them, the call that acts on the result.
Lines that do the same job stay together, however many there are,
such as a row of similar assignments, copies into one buffer, or one call repeated for each field.
A long run is a prompt to look for steps, not a reason to add a gap.

```cpp
// Good — one job, one block; a gap anywhere in it would split nothing
buffer.obs.index_copy_(0, rows, trajectory.obs);
buffer.actions.index_copy_(0, rows, trajectory.actions);
buffer.logProbs.index_copy_(0, rows, trajectory.logProbs);
buffer.values.index_copy_(0, rows, trajectory.values);
buffer.advantages.index_copy_(0, rows, advantages);
buffer.returns.index_copy_(0, rows, returns);

// Good — three steps: gather, compute, record
const torch::Tensor values = critic.Predict(obs);
const torch::Tensor nextValues = critic.Predict(nextObs);

const torch::Tensor advantages = ComputeGAE(rewards, values, nextValues, dones, gamma, lambda);

report["Advantage Mean"] = advantages.mean().item<float>();
report["Advantage Std"] = advantages.std().item<float>();
```

**SPACE-2.** Put a blank line above every comment that introduces a block.
Never let a comment touch the previous statement.

**SPACE-3.** Put a blank line between a setup group and the logic that consumes it,
for example after a run of variable declarations, before the loop or branch that uses them.

**SPACE-4.** Put one blank line before and one after a multi-line `if`, `for`, `while`, `switch`, or `try` block that sits among other statements.
No blank line is needed right after an opening `{`, right before a closing `}`, or between `}` and `else`.

**SPACE-5.** Put a blank line before a `return` that caps off a computation.

**SPACE-6.** Put a blank line between function definitions, in `.cpp` files and in class bodies alike.
Stacked definitions with no space between them read as one long block.

**SPACE-7.** In a class body, a declaration that spans several lines has a blank line above it and below it.
Single-line declarations without comments can sit next to each other.

```cpp
// Avoid — the wrapped declarations run into their neighbours
const torch::Tensor& Values() const;
RestorePlan PlanRestore(
	const std::filesystem::path& folder,
	const std::vector<std::string>& savedNames
) const;
void SaveStats(nlohmann::json& stats) const;
RocketForge::ValueHeadsLoadResult LoadStats(const nlohmann::json& stats);

// Good
const torch::Tensor& Values() const;

RestorePlan PlanRestore(
	const std::filesystem::path& folder,
	const std::vector<std::string>& savedNames
) const;

void SaveStats(nlohmann::json& stats) const;
RocketForge::ValueHeadsLoadResult LoadStats(const nlohmann::json& stats);
```

**SPACE-8.** In a class body, leave a blank line between members that each carry their own comment,
and between a member function with a multi-line body and its neighbors.

**SPACE-9.** One blank line is the unit of separation; never use two in a row.

**SPACE-10.** When you construct GUI widgets, separate the logical groups:
create the widgets, configure them, add them to the layout, and connect the signals.

```cpp
// Avoid — everything squished; reader can't tell the groups apart
auto* form = new QFormLayout();
m_agentCombo = new AgentComboBox(this);
m_buildCombo = new BuildComboBox(this);
form->addRow("Agent:", m_agentCombo);
form->addRow("Build:", m_buildCombo);
m_startBtn = new QPushButton("Start", this);
connect(m_agentCombo, &AgentComboBox::AgentChanged, this, &Foo::OnAgentChanged);
connect(m_startBtn, &QPushButton::clicked, this, &Foo::OnStartClicked);

// Good — blank lines separate construction, layout, and wiring
auto* form = new QFormLayout();
m_agentCombo = new AgentComboBox(this);
m_buildCombo = new BuildComboBox(this);
form->addRow("Agent:", m_agentCombo);
form->addRow("Build:", m_buildCombo);

m_startBtn = new QPushButton("Start", this);

connect(m_agentCombo, &AgentComboBox::AgentChanged, this, &Foo::OnAgentChanged);
connect(m_startBtn,   &QPushButton::clicked,        this, &Foo::OnStartClicked);
```

The rules together, on ordinary logic:

```cpp
// StageQueueRunner.cpp

// Avoid — comments touch the code above, and the steps run together
std::optional<RocketForge::SegmentVersionNumber> explicitVersion = entry.versionOverride;
// A user-supplied versionOverride wins over the allocated segment id.
if (!action.startNewReuseSegmentId.empty() && !explicitVersion.has_value()) {
	RocketForge::SegmentVersionNumber vn{};
	std::sscanf(action.startNewReuseSegmentId.c_str(), "v%d.%d", &vn.major, &vn.minor);
	explicitVersion = vn;
}
RocketForge::SegmentVersionNumber assigned = AllocateTrainingSegment(stage.get(), entry.versionIncrement, explicitVersion, entry.versionNotes);
entry.createdSegmentId = RocketForge::MakeSegmentVersionId(assigned.major, assigned.minor);

// Good
std::optional<RocketForge::SegmentVersionNumber> explicitVersion = entry.versionOverride;

// A user-supplied versionOverride wins over the allocated segment id.
if (!action.startNewReuseSegmentId.empty() && !explicitVersion.has_value()) {
	RocketForge::SegmentVersionNumber vn{};
	std::sscanf(action.startNewReuseSegmentId.c_str(), "v%d.%d", &vn.major, &vn.minor);
	explicitVersion = vn;
}

RocketForge::SegmentVersionNumber assigned = AllocateTrainingSegment(stage.get(), entry.versionIncrement, explicitVersion, entry.versionNotes);
entry.createdSegmentId = RocketForge::MakeSegmentVersionId(assigned.major, assigned.minor);
```

### Statements

**STMT-1.** Keep one statement per line.
The statement controlled by an `if`, `for`, or `while` goes on the next line, even when it's short.
Never put two statements on one line.

**STMT-2.** A function body goes on its own lines.
The one exception is a member defined inside its class whose body is a single short statement, such as an accessor:
`bool IsLive() const { return _live; }`.

```cpp
// Avoid — a condition, a call and a function body on one line
void Critic::SaveStats(nlohmann::json& stats) const { if (auto* heads = HeadStats()) SaveValueHeads(stats, *heads); }

// Good
void Critic::SaveStats(nlohmann::json& stats) const {
	if (auto* heads = HeadStats())
		SaveValueHeads(stats, *heads);
}
```

### Line length

**LEN-1.** The maximum line length is 140 columns, counting a tab as four.
Avoid splitting a statement across lines when it fits within that limit.

```cpp
// Avoid — this fits on one line
const bool userExplicitlyChoseNew =
	(i == 0) && entry.bootstrap.mode == BootstrapConfig::Mode::New;

// Fine — clearly too long for one line
const bool userPickedDifferentExistingVersion = (i == 0) &&
	entry.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting &&
	!entry.bootstrap.selectedExistingVersionId.empty() &&
	entry.bootstrap.selectedExistingVersionId != entry.createdSegmentId;
```

## Tests

Tests use GoogleTest, and include `TestSupport.h` for the shared helpers.

**TEST-1.** Name each test `TEST(<Unit>, <Behavior>)`,
where `<Unit>` is the class or function under test, in PascalCase without underscores:

```cpp
TEST(GAE, PropagatesWithinEpisodesAndStopsAtNormalTerminals) { ... }
```

**TEST-2.** Skip a test only for a missing environment, such as a gitignored asset or absent hardware,
or for an opt-in run gated by an environment variable, such as a benchmark.
Never skip to avoid a failure.
Use `ROCKETFORGE_REQUIRE_ROCKETSIM()`, `ROCKETFORGE_REQUIRE_COLLISION_MESHES()`, or `ROCKETFORGE_REQUIRE_CUDA()`
as the first statement of the `TEST` body.
They're macros because `GTEST_SKIP()` returns from the function that it's written in.
A test needs `ROCKETFORGE_REQUIRE_ROCKETSIM()` whenever it builds an arena,
including indirectly, for example through an `EnvSet`, `Agent::GetObsSize()`, or a policy match.

**TEST-3.** Never write to a fixed path under the system temp directory.
Use `RocketForgeTests::TestTempDir(label)`, which is unique per test and per process,
so parallel CTest runs can't collide.

**TEST-4.** For new floating-point comparisons, prefer `ASSERT_NEAR(actual, expected, tolerance)`.
An `ASSERT_*` inside a `void` helper stops the whole test; for an example, see `InstallTestEnvironment`.
A helper that returns a value can't contain `ASSERT_*`;
return the value and assert in the test.

**TEST-5.** Several cases of one function read best as one table-driven test:
a local `Case` struct, a `cases[]` array, and a loop.
Give each case a `label`, or reuse a field that already names it,
and call `SCOPED_TRACE(testCase.label)` so that a failure names its row.

**TEST-6.** Add each new test file to `ForgeTrainingTests/CMakeLists.txt` explicitly; the file list doesn't use GLOB.

## Formatting with `.clang-format`

The repository-root `.clang-format` file encodes the mechanical layout rules on this page:
tabs, 140 columns, attached braces, PARAM-1 to PARAM-3, SPACE-6, and STMT-1 and STMT-2.
It can't judge where a function's steps begin, so the other SPACE rules are still yours to apply.
[`tools/build/readability/`](../tools/build/readability/README.md) formats only the lines a change touched,
lists the spacing problems clang-format leaves, and checks that a layout pass changed nothing but layout.
It requires clang-format 16 or later; the copy bundled with Visual Studio 2022 qualifies.

**FMT-1.** Format only code that you're writing or changing.
Use "format selection", `git clang-format`, or `format_changed.py`, never "format document" on an existing file.
Much of the existing code predates the config,
so formatting a whole file produces a large unrelated diff
and strips hand-written alignment that the standards allow.

Keep editor formatting manual:

- Leave format-on-save off.
- In Visual Studio, consider turning off format-on-`}` and format-on-paste,
  in **Tools > Options > Text Editor > C/C++ > Code Style > Formatting**,
  because closing an existing block can reformat all of it.

`ForgeGUI/` is mostly indented with spaces, while the config uses tabs,
so check the indentation when you format GUI code.

**FMT-2.** The formatter never aligns consecutive assignments or declarations.
Where alignment helps readability, align by hand,
and wrap the block in `// clang-format off` and `// clang-format on`.

## Macros and registry

**REG-1.** Register agents and stages above their constructor definitions, in the `.cpp` file.

```cpp
// ExampleAgent.cpp

REGISTER_AGENT("example-agent", ExampleTrainingAgent)

ExampleTrainingAgent::ExampleTrainingAgent() {
    agentName = "example-agent";
    maxTeamSize = 1;
    sharedHead.layerSizes = { 256, 256 };
    policy.layerSizes    = { 256, 256, 256 };
    critic.layerSizes    = { 256, 256, 256 };
}
```

```cpp
// ExampleTrainingPlan.cpp

static const RocketForge::StageCompatInfo exampleCompatInfo{};
REGISTER_STAGE("example-basic-score", ExampleTrainingStage_BasicScore, exampleCompatInfo)

ExampleTrainingStage_BasicScore::ExampleTrainingStage_BasicScore() {
    ...
}
```

## CMake conventions

**CMAKE-1.** Every module's `CMakeLists.txt` file follows this structure:

```cmake
cmake_minimum_required(VERSION 3.10)
project("ModuleName")

file(GLOB_RECURSE FILES_SRC "src/*.cpp" "src/*.h")
add_library(ModuleName OBJECT ${FILES_SRC})

set_target_properties(ModuleName PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(ModuleName PROPERTIES CXX_STANDARD 20)

target_link_libraries(ModuleName PUBLIC SomeDependency)
```

All targets must use C++20.
Always set `LINKER_LANGUAGE CXX` explicitly.
Use `GLOB_RECURSE` to pick up all sources under `src/`.

**CMAKE-2.** Use the provided CMake presets instead of configuring manually:

| Preset | Purpose |
|--------|---------|
| `forge` | Console trainer, tests, and the GUI when Qt is found (Windows). |
| `rlbot` | RLBot only. |
| `forge-console-linux` | Console trainer only (Linux and Docker). |
| `forge-gui-linux` | Console trainer, tests, and ForgeGUI (Linux, with Qt 6). |

Pick targets through the build presets (such as `build-console`, `build-gui`, and `build-tests`) instead of adding a configure preset:
each configure preset is a separate build tree that compiles ForgeTraining from scratch.
