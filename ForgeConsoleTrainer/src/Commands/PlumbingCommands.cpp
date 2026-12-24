#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"

#include "AgentModelPaths.h"
#include "Settings/ForgePresets.h"
#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"
#include "StageQueue/SyncManifest.h"
#include "StaticOpponents/SkillReferenceSelection.h"
#include "Storage/BuildStorage.h"
#include "Storage/SettingsFileLock.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <cctype>
#include <filesystem>
#include <iostream>
#include <optional>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const size_t MAX_DOCKER_TAG_LENGTH = 128;

	/** A missing path the user named is a usage error; a missing default file means the agent has no settings yet. */
	void RequireSettingsFile(const fs::path& settingsPath, const string& agentName, bool userNamedPath) {
		if (fs::exists(settingsPath))
			return;

		if (userNamedPath)
			throw CliUsageError("settings file not found: " + settingsPath.string());

		throw CliRuntimeError("no forge_settings.json for " + agentName + " at " + settingsPath.string());
	}

	/** Never creates a missing settings file: plumbing reads settings, and only merge-segment-ids writes back an existing one. */
	ForgeSettings LoadExistingSettings(const fs::path& settingsPath, const string& agentName, bool userNamedPath)
	{
		RequireSettingsFile(settingsPath, agentName, userNamedPath);

		const ForgeSettingsLoadResult loaded = LoadForgeSettings(settingsPath);
		if (!loaded.ok) {
			string message = "could not load " + settingsPath.string();
			for (const JsonError& error : loaded.errors)
				message += "\n  " + error.ToString();
			throw CliRuntimeError(message);
		}

		return loaded.value;
	}

	/** The remote copy of a settings file as the last sync left it, kept beside the local file. */
	fs::path LastSyncedSettingsPath(const fs::path& settingsPath) {
		const fs::path fullPath = fs::absolute(settingsPath);

		return fullPath.parent_path() / ("." + fullPath.filename().string() + ".synced");
	}

	void SaveLastSyncedSettings(const fs::path& remotePath, const fs::path& settingsPath) {
		const fs::path syncedPath = LastSyncedSettingsPath(settingsPath);
		error_code copyError;
		fs::copy_file(remotePath, syncedPath, fs::copy_options::overwrite_existing, copyError);

		if (copyError)
			throw CliRuntimeError("failed to write " + syncedPath.string() + ": " + copyError.message());
	}

	/** Valid Docker image tag: [A-Za-z0-9_][A-Za-z0-9_.-]*, at most 128 characters. */
	string SanitizeDockerTag(const string& text)
	{
		string tag;
		for (char c : text) {
			const unsigned char uc = static_cast<unsigned char>(c);
			tag.push_back(std::isalnum(uc) || c == '_' || c == '.' || c == '-' ? c : '-');
		}

		while (!tag.empty() && (tag.front() == '.' || tag.front() == '-'))
			tag.erase(tag.begin());

		if (tag.size() > MAX_DOCKER_TAG_LENGTH)
			tag.resize(MAX_DOCKER_TAG_LENGTH);

		return tag.empty() ? "build" : tag;
	}

	string PresetSettingsRelativePath(const string& agentName, const string& presetName)
	{
		return MakeRepoRelativePath(GetPresetSettingsPath(agentName, presetName));
	}

	int RunModelsPathCommand(const CliArgs& args)
	{
		const string agentName = ResolveAgent(args);
		PrintResolved(cerr, { { "agent", agentName } });

		cout << ResolveAgentModelsRelativePath(agentName) << "\n";

		return 0;
	}

	int RunSettingsPathCommand(const CliArgs& args)
	{
		const string agentName = ResolveAgent(args);

		// The file may not exist yet (a pod asks before the sync brings it), so --preset is only checked as a name.
		const optional<string> preset = args.Get("--preset");
		if (preset.has_value())
			RequireValidPresetName(*preset, agentName);

		const string presetName = preset.value_or(LoadSelectedPreset(agentName));
		PrintResolved(cerr, { { "agent", agentName }, { "preset", presetName } });

		cout << PresetSettingsRelativePath(agentName, presetName) << "\n";

		return 0;
	}

	int RunBuildInfoCommand(const CliArgs& args)
	{
		const string agentName = ResolveAgent(args);
		const fs::path settingsPath = ResolveSettingsPath(args, agentName);
		const string buildName = ResolveBuild(args, agentName, settingsPath);

		ForgeSettings settings = LoadExistingSettings(settingsPath, agentName, args.Get("--file").has_value());
		settings.agentName = agentName;
		settings.buildName = buildName;

		PrintResolved(cerr, { { "agent", agentName }, { "preset", ResolvedPresetLabel(args, agentName) }, { "build", buildName } });

		BuildStorage storage(ResolveAgentModelsFolder(agentName), buildName);
		const string buildFolder = storage.BuildRoot().filename().string();
		const QueueStart start = ResolveQueueStart(settings);

		// The queue's start segment, else the last-trained segment, else a never-trained build.
		string segment = start.resolved ? start.segmentId : string();
		if (segment.empty())
			segment = storage.LoadBuild().activeSegmentId;
		if (segment.empty())
			segment = "new";

		cout << "BUILD_NAME=" << buildName << "\n";
		cout << "BUILD_FOLDER=" << buildFolder << "\n";
		cout << "MODELS_REL=" << ResolveAgentModelsRelativePath(agentName) << "\n";
		cout << "START_STAGE=" << start.stageName << "\n";
		cout << "START_SEGMENT=" << segment << "\n";
		cout << "IS_NEW=" << (start.isNew ? 1 : 0) << "\n";
		cout << "TAG=" << SanitizeDockerTag(buildFolder + "-" + segment) << "\n";

		// Static opponents and skill references live under their own source agent's Models tree,
		// outside the build folder, so a machine syncing this build needs them listed separately.
		const vector<string> staticOpponentPaths = ListOpponentModelSyncPaths(agentName, buildName);
		for (size_t i = 0; i < staticOpponentPaths.size(); i++)
			cout << "STATIC_OPPONENT_" << i << "=" << staticOpponentPaths[i] << "\n";

		return 0;
	}

	const pair<const char*, SyncManifestScope> MANIFEST_SCOPE_OPTIONS[] = {
		{"--metadata-only", SyncManifestScope::MetadataOnly},
		{"--temp-checkpoints", SyncManifestScope::TempCheckpoints},
		{"--unsaved-autosaves", SyncManifestScope::UnsavedAutosaves},
	};

	int RunSyncManifestCommand(const CliArgs& args)
	{
		SyncManifestScope scope = SyncManifestScope::Full;
		int scopeCount = 0;

		for (const auto& [option, optionScope] : MANIFEST_SCOPE_OPTIONS) {
			if (!args.Has(option))
				continue;

			scope = optionScope;
			++scopeCount;
		}

		if (scopeCount > 1)
			throw CliUsageError("--metadata-only, --temp-checkpoints and --unsaved-autosaves are mutually exclusive");

		// --file is the copy to read (often a pulled remote one); the manifest always lists the preset's own file.
		const bool allowPresetWithFile = true;
		const string agentName = ResolveAgent(args);
		const string presetName = ResolvePresetName(args, agentName, allowPresetWithFile);
		const fs::path settingsPath = SettingsPathForPreset(args, agentName, presetName);

		// --build is taken as given: a pull lists a build that may so far exist only on the remote.
		const optional<string> buildOverride = args.Get("--build");
		const string buildName = buildOverride.has_value() ? *buildOverride : ResolveBuild(args, agentName, settingsPath);

		ForgeSettings settings = LoadExistingSettings(settingsPath, agentName, args.Get("--file").has_value());
		settings.agentName = agentName;
		settings.buildName = buildName;

		PrintResolved(cerr, { { "agent", agentName }, { "preset", presetName }, { "build", buildName } });

		// A param test with every arm skipped expands to no entries, yet its recorded segments still sync.
		if (settings.stages.empty() && !settings.paramTest.has_value())
			throw CliRuntimeError("the stage queue for '" + agentName + "' is empty");

		BuildStorage storage(ResolveAgentModelsFolder(agentName), buildName);
		SegmentInspector inspect = [&buildName](const string& agent, const string&, const string& segmentId) {
			return InspectSegmentFromDisk(agent, buildName, segmentId);
		};

		SyncManifestContext context;
		context.modelsRel = ResolveAgentModelsRelativePath(agentName);
		if (!args.Has("--no-settings"))
			context.settingsRel = PresetSettingsRelativePath(agentName, presetName);
		context.staticOpponentGlobs = ListOpponentModelSyncPaths(agentName, buildName);

		const SyncManifest manifest = BuildSyncManifest(settings, storage, inspect, context);
		cout << FormatRcloneFilter(manifest, scope);

		return 0;
	}

	int RunMergeSegmentIdsCommand(const CliArgs& args)
	{
		const optional<string> from = args.Get("--from");
		if (!from.has_value())
			throw CliUsageError("--from <path> is required: the settings file whose recorded segment ids are adopted");

		const string agentName = ResolveAgent(args);
		const fs::path localPath = ResolveSettingsPath(args, agentName);

		PrintResolved(cerr, { { "agent", agentName }, { "preset", ResolvedPresetLabel(args, agentName) }, { "settings", localPath.string() } });

		const bool fromIsUserNamed = true;
		const fs::path remotePath = *from;
		const ForgeSettings remote = LoadExistingSettings(remotePath, agentName, fromIsUserNamed);

		if (args.Has("--mark-synced")) {
			SaveLastSyncedSettings(remotePath, localPath);
			return 0;
		}

		const bool localIsUserNamed = args.Get("--file").has_value();
		RequireSettingsFile(localPath, agentName, localIsUserNamed);
		const SettingsFileLock lock(localPath); // A run writes the whole file as it records progress, which would undo this merge.
		ForgeSettings local = LoadExistingSettings(localPath, agentName, localIsUserNamed);

		const ForgeSettingsLoadResult lastSynced = LoadForgeSettings(LastSyncedSettingsPath(localPath));
		const RecordedProgressMerge merge = MergeRecordedSegmentIds(local, remote, lastSynced.ok ? &lastSynced.value : nullptr);

		if (merge.updated > 0) {
			string saveError;
			if (!RocketForge::JsonSaveToFile(local, localPath, &saveError))
				throw CliRuntimeError("failed to save " + localPath.string() + ": " + saveError);
		}

		// After the save: a merge cut off in between is then repeated, which changes nothing.
		SaveLastSyncedSettings(remotePath, localPath);
		cout << "Adopted " << merge.updated << " recorded progress change(s) into " << localPath.string() << "\n";

		const string buildName = BuildNameOrDefault(remote);
		const BuildStorage storage(ResolveAgentModelsFolder(agentName), buildName);
		string missing;

		for (const string& id : merge.adoptedSegmentIds) {
			if (!storage.LoadSegmentById(id).has_value())
				missing += " " + id;
		}

		if (!missing.empty())
			cout << "Not on this machine yet:" << missing << ". Pull before you train this preset here.\n";

		if (!merge.unplacedSegmentIds.empty()) {
			cout << "Not adopted:";

			for (const string& id : merge.unplacedSegmentIds)
				cout << " " << id;

			cout << " (build " << buildName << "). No local entry clearly matches, or it recorded another segment since the last sync.\n";
		}

		return 0;
	}

	const char* const MODELS_PATH_USAGE =
		"Usage: ForgeConsoleTrainer models-path [--agent <name>]\n"
		"\n"
		"Prints the agent's Models directory relative to the repo root, as the only line on stdout.\n"
		"Needs no forge_settings.json.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n";

	const char* const SETTINGS_PATH_USAGE =
		"Usage: ForgeConsoleTrainer settings-path [--agent <name>] [--preset <name>]\n"
		"\n"
		"Prints the preset's settings file relative to the repo root, as the only line on stdout.\n"
		"Needs no settings file: --preset is checked as a name only, since the file may not have arrived yet.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n";

	const char* const BUILD_INFO_USAGE =
		"Usage: ForgeConsoleTrainer build-info [options]\n"
		"\n"
		"Prints KEY=VALUE lines on stdout describing the build a queue run trains:\n"
		"BUILD_NAME, BUILD_FOLDER, MODELS_REL, START_STAGE, START_SEGMENT, IS_NEW, TAG,\n"
		"then one STATIC_OPPONENT_<i> line per opponent model folder outside the build.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --build <name>    Build (default: the build in the preset's settings file)\n"
		"  --file <path>     Settings file to read instead of the preset's (it must exist)\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n";

	const char* const SYNC_MANIFEST_USAGE =
		"Usage: ForgeConsoleTrainer sync-manifest [options]\n"
		"\n"
		"Prints an rclone filter list on stdout of the files a preset's run needs (for push, pull and pod seed):\n"
		"the preset's own settings file, build and segment metadata, every segment of the stage queue\n"
		"or of every param-test arm (skipped arms included), their pools, the static opponents,\n"
		"and each transfer stage's teacher checkpoint.\n"
		"\n"
		"Options:\n"
		"  --agent <name>        Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --build <name>        Build to list, taken as given (default: the build in the settings file)\n"
		"  --preset <name>       Preset whose settings file the list names: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --file <path>         Settings file to read instead of the preset's, such as a pulled remote copy (it must exist).\n"
		"                        Combines with --preset, unlike every other command: the list still names the preset's file,\n"
		"                        and --preset is checked as a name only, since that file is not read\n"
		"  --metadata-only       List only build and segment metadata\n"
		"  --temp-checkpoints    List only the queue segments' autosaves (temp_checkpoints/)\n"
		"  --unsaved-autosaves   List only the newest autosave of each queue segment whose last saved checkpoint is older\n"
		"  --no-settings         Leave the preset's settings file out of the list\n";

	const char* const MERGE_SEGMENT_IDS_USAGE =
		"Usage: ForgeConsoleTrainer merge-segment-ids --from <path> [options]\n"
		"\n"
		"Copies the segment ids recorded in another copy of a preset's settings (a remote run's)\n"
		"into the local preset's settings file, keeping every other local edit.\n"
		"A queue adopts ids entry by entry; a param test adopts each arm's ids and skipped flag by arm name.\n"
		"Entries that the other copy's run finished start over, as they do when a run finishes here.\n"
		"Only progress recorded since the last sync is adopted, so progress reset here stays reset;\n"
		"the first merge into a file has no last sync and adopts everything the other copy recorded.\n"
		"Lists the recorded segments that no local entry clearly matches.\n"
		"A queue and a param test adopt nothing from each other, nor do files that name different builds.\n"
		"Fails while a training run is using the local file.\n"
		"\n"
		"Options:\n"
		"  --from <path>     Settings file whose recorded segment ids are adopted (required)\n"
		"  --mark-synced     Adopt nothing; only remember --from as the copy last synced, such as after uploading it\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --file <path>     Local settings file to update instead of the preset's\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n";
}

vector<CliCommand> RocketForge::Cli::PlumbingCommands()
{
	const string group = "Script plumbing";

	CliCommand modelsPath;
	modelsPath.name = "models-path";
	modelsPath.group = group;
	modelsPath.summary = "Prints the agent's Models directory relative to the repo root";
	modelsPath.usage = MODELS_PATH_USAGE;
	modelsPath.options.valueOptions = { "--agent" };
	modelsPath.run = RunModelsPathCommand;

	CliCommand settingsPath;
	settingsPath.name = "settings-path";
	settingsPath.group = group;
	settingsPath.summary = "Prints the preset's settings file relative to the repo root";
	settingsPath.usage = SETTINGS_PATH_USAGE;
	settingsPath.options.valueOptions = { "--agent", "--preset" };
	settingsPath.run = RunSettingsPathCommand;

	CliCommand buildInfo;
	buildInfo.name = "build-info";
	buildInfo.group = group;
	buildInfo.summary = "Prints KEY=VALUE lines describing the build (folder, Models path, start segment, image tag)";
	buildInfo.usage = BUILD_INFO_USAGE;
	buildInfo.options.valueOptions = { "--agent", "--build", "--file", "--preset" };
	buildInfo.run = RunBuildInfoCommand;

	CliCommand syncManifest;
	syncManifest.name = "sync-manifest";
	syncManifest.group = group;
	syncManifest.summary = "Prints an rclone filter list of the files a preset's run needs (for push/pull/seed)";
	syncManifest.usage = SYNC_MANIFEST_USAGE;
	syncManifest.options.valueOptions = { "--agent", "--build", "--file", "--preset" };
	syncManifest.options.switches = {"--metadata-only", "--temp-checkpoints", "--unsaved-autosaves", "--no-settings"};
	syncManifest.run = RunSyncManifestCommand;

	CliCommand mergeSegmentIds;
	mergeSegmentIds.name = "merge-segment-ids";
	mergeSegmentIds.group = group;
	mergeSegmentIds.summary = "Copies the segment ids recorded in another settings file (--from) into the local preset's file";
	mergeSegmentIds.usage = MERGE_SEGMENT_IDS_USAGE;
	mergeSegmentIds.options.valueOptions = { "--agent", "--file", "--preset", "--from" };
	mergeSegmentIds.options.switches = {"--mark-synced"};
	mergeSegmentIds.run = RunMergeSegmentIdsCommand;

	return { modelsPath, settingsPath, buildInfo, syncManifest, mergeSegmentIds };
}
