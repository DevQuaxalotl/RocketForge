# Import models

An *imported model* is a trained policy that you copy into an agent from outside its own builds.
It can be an old checkpoint from another run or machine, or the policy of a bot that someone else released.

You can use an imported model in three places:

- In training, as a frozen opponent: click **Static Opponents...** on the **Training** tab.
- On the **Model Benchmarking** tab, alongside the agent's own segments.
- On the **Debug** tab, by choosing the agent with no build selected.

Imported models are frozen: you can't train them further.

How much work an import takes depends on where the model comes from:

- **A RocketForge checkpoint** brings its agent setup with it, so you can usually [import it](#import-a-model) directly.
- **An older checkpoint, or a bot from somewhere else**, needs an agent that matches it.
  See [Match the agent to the model](#match-the-agent-to-the-model),
  and for another bot, [Import a bot from somewhere else](#import-a-bot-from-somewhere-else).

## Import a model

1. In ForgeGUI, open **File Management** and click **Import Model...** under **Storage**.
1. In **Agent**, choose the agent that will use the model.
1. In **Model folder**, click **Browse...**, or paste a path and press Enter.
   Choose one of these folders:

   - A folder that holds the model files: `POLICY.lt` and `SHARED_HEAD.lt`, or `INFERENCE_POLICY.json` for a scripted policy.
   - A folder of numbered checkpoints, such as an old GigaLearn run folder.
   - A RocketForge segment folder, `Models/<build>/segments/<id>_<stage>/`, or one checkpoint inside it.

   If the folder holds several checkpoints, the import uses the newest one.
1. In **Name**, check the name that model lists will show, and change it if you want.

   For a RocketForge checkpoint, the name starts as the build and segment.
   For any other folder, it starts as the folder's name.
   Generic names such as `rlbot` are skipped, so `ExampleBotpack/rlbot` becomes `ExampleBotpack`.
   **Saves to** shows where the model will be copied: `<agent's Models folder>/Imported Models/<name>/`.
1. Read the summary, which tells you the following:

   - Which files will be copied, and their total size.
   - Whether the folder has a policy that can play.
   - Whether the critic, optimizers, and running stats are included.
   - Whether the model loads into the agent's networks.
     If it doesn't, see [Match the agent to the model](#match-the-agent-to-the-model).
1. Optional: open **Where it came from (optional)** and fill in **Build**, **Made from**, **Stage**, and **Notes**.

   These labels are for your reference and don't change how the model is used.
   **File Management** and **Model Benchmarking** show them.
   For a RocketForge segment, they're filled in for you.
   For any other folder, they start empty, with **Made from** set to `1.0`.
1. Click **Import**.

   If a model with that name already exists, select **Replace the existing model with this name**, or choose another name.

A static opponent always plays through the agent it was imported into.
You can therefore import a model into one agent and use it as an opponent while you train a different agent.

## Match the agent to the model

A model's weights only work in networks of the right shape, with the observations and actions it was trained on.
RocketForge gets those from the agent you import into, together with the *agent setup*:
a saved record of the observation builder, action parser, network sizes, and timing.

**If the model has an agent setup,** RocketForge uses it.
It's either `agent_setup.json` beside the weights, or, for a RocketForge checkpoint, the setup saved with its segment.
The agent only has to provide the observation builder and action parser that the setup names.

**If the model has no agent setup,** the agent's own code must match the model in all of these:

- The observation builder, so the network gets the same number of inputs.
- The action parser, so the policy has the same number of outputs.
- The shared head and policy layer sizes, the hidden activations, and the layer norm settings.
- The tick skip and action delay.

The import window tests whether the model loads.
If it doesn't, the message names the file and layer that don't fit, for example:

`POLICY.lt layer 0.weight is 1024 x 1024 in the file, but 512 x 295 in example-agent's network.`

That test can't find every mismatch.
A model with the wrong tick skip or action delay loads, but plays at the wrong rate.

You can import a model that doesn't fit yet, but it won't load until you change the agent to match.
Until then, training against it stops at startup with a load error, and the **Model Benchmarking** and **Debug** tabs can't load it.

## Import a bot from somewhere else

A bot released elsewhere, such as an RLBot bot built on GigaLearn,
usually ships its policy as `POLICY.lt` and `SHARED_HEAD.lt` next to its RLBot files.
RocketForge needs an agent that observes and acts exactly like that bot.

Before you use or share someone else's model, check the bot's license.

1. Create a bot for it, for example with `ForgeConsoleTrainer create-bot <Name>`.
   For more information, see [Add a bot](../AddingABot.md).
1. Port the bot's observation builder and action parser into the new bot,
   and register them with `REGISTER_OBS_BUILDER` and `REGISTER_ACTION_PARSER`.

   Give each one a name that nothing else registers.
   If two register the same name, the program stops at startup with an error that names it.
1. Port any kickoff controller, or other controller that runs every tick, that the bot uses.
1. In the agent's constructor, in `Bots/<Name>/<Name>Agent/src/<Name>Agent.cpp`, copy the bot's settings:

   - `obsBuilderName` and `actionParserName`
   - `tickSkip`, `actionDelay`, and `maxTeamSize`
   - `sharedHead.layerSizes` and `policy.layerSizes`
   - the hidden activations and layer norm settings

   The bot's own source usually sets these where it creates its inference model.
   Check `actionDelay` in particular: it's 0 unless you set it, and many bots trained with `tickSkip - 1`.
1. Reconfigure and rebuild, so that the new agent exists.
1. [Import the bot's model folder](#import-a-model) into the new agent,
   and check that the summary says the model loads into the agent's networks.

### Policies that aren't GigaLearn checkpoints

The packaged RLBotPack bots, **Necto**, **Nexto**, and **Element**, show how to bring in a policy from another framework.
Each is its own agent with ported observations and actions,
and its model is converted to TorchScript and described by an `INFERENCE_POLICY.json`.
For more information, see [Public inference agents](../../Bots/PublicBots/README.md) and the conversion scripts in `Bots/PublicBots/tools/`.

## Use imported models from the console

The console trainer can list and render imported models, but it can't import them:

- `ForgeConsoleTrainer list imported-models --agent <agent>` prints each model's folder name.
- `ForgeConsoleTrainer debug --agent <agent> --imported <folder> --stage <stage>` renders one.

For more information, see [Console trainer](../CLI/ConsoleTrainer.md).

## Set a model's rating

If you know how strong a model is, you can record its MMR.
The [skill reference picker](TrainingDashboard.md#skill) then fills it in when you select the model.

The import doesn't write a rating, so add `default_reference_mmr` to the model's `imported_model.json` by hand, with a value for each team size:

```json
"default_reference_mmr": { "1v1": 827, "2v2": 1331, "3v3": 1187 }
```

Without it, the picker uses the ratings that skill tests measured, if the model's `RUNNING_STATS.json` has any.

## Files in an imported model

The import copies only model files, and puts them all directly in the new folder.
Anything else, such as `bot.toml`, a logo, `policy_versions/`, or older checkpoints, is left behind.

| Files | What they hold |
|---|---|
| `POLICY.lt`, `SHARED_HEAD.lt` | The policy. A model with only its policy files can play. |
| `INFERENCE_POLICY.json`, and the weight files it names when they sit beside it | A scripted policy. |
| `agent_setup.json` | The agent setup. |
| `RUNNING_STATS.json` | Running statistics and training counters. |
| `CRITIC.lt`, `CRITIC2.lt`, `CRITIC3.lt`, and further numbered files | PPO's critic networks. |
| `AUX_CRITIC.lt` | PPG's auxiliary critic. |
| `*_OPTIM.lt` | The optimizer state of each network. |
| `GOAL_CRITIC.lt`, `CRITIC_TRUNK.lt`, `HLG*`, `REACH_*`, `SIL_*` | The extra critic, reachability, and self-imitation heads. |
| `TRANSFER_ADAM.lt` | The optimizer state of a [transfer](TransferLearning.md). |
| `PPG_AUX_BUFFER.lt` | The rows of an unfinished PPG auxiliary cycle, which can make this file large. |

The critic and optimizer files don't affect how an imported model plays.

A full HL-Gauss checkpoint has `HLG.lt`, `HLG_OPTIM.lt`, and `HLG_STATE.json`.
The last one records the bin layout, whether the head is still warming up, and the number of trained passes.
A checkpoint trained with reachability also has the reachability state, head weights, and their optimizers.

The import also writes `imported_model.json`, which records the model's name, source, and notes, and what the model can be used for.
It includes the number of PPO critic networks, and how many of them, counting from the first, have their weight and optimizer files.

You can also copy a model folder into `Imported Models/` by hand.
RocketForge lists it without an `imported_model.json`, but it then has no name, source, or notes.
