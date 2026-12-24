#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/Confirm.h"

#include "AgentModelPaths.h"
#include "ForgeTraining.h"
#include "SaveConverter/SaveConverter.h"
#include "Settings/ForgeSettings.h"
#include "Storage/BuildStorage.h"
#include "Storage/TrainingBuildLock.h"
#include "TrainingSetup/MultiModeExportConfig.h"
#include "TrainingSetup/SubmittalExport/SubmittalExport.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingSetup/VersionManagement.h"
#include "TrainingStage.h"

#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const size_t CHECKPOINTS_TO_KEEP = 1;

	struct BuildTarget {
		string agentName;
		string buildName;
	};

	BuildTarget ResolveBuildTarget(const CliArgs& args)
	{
		BuildTarget target;
		target.agentName = ResolveAgent(args);
		target.buildName = ResolveBuild(args, target.agentName, ResolveSettingsPath(args, target.agentName));

		return target;
	}

	/**
	 * The stage the version functions find segments through.
	 * Scoped to the target build so another build's same-numbered segment is never touched.
	 */
	unique_ptr<TrainingStage> CreateStageFor(const BuildTarget& target, const RocketForge::SegmentVersionSummary& segment) {
		unique_ptr<TrainingStage> stage = CreateTrainingStage(target.agentName, segment.stageName, {}, {});
		if (!stage)
			throw CliRuntimeError("segment " + segment.id + " was trained with stage '" + segment.stageName + "', which is not registered");

		stage->learnerConfig.runtime.buildName = target.buildName;

		return stage;
	}

	string CheckpointCount(size_t count)
	{
		return to_string(count) + (count == 1 ? " checkpoint" : " checkpoints");
	}

	/** Everything DeleteVersion removes, in words. */
	string DescribeSegmentContents(const RocketForge::SegmentVersionSummary& segment) {
		const fs::path tempRoot = fs::path(segment.rootPath) / BuildStorage::TEMP_CHECKPOINTS_FOLDER_NAME;
		const size_t autosaves = RocketForge::CheckpointFolders::FindNumberedDirs(tempRoot).size();

		string contents = CheckpointCount(segment.modelCount) + ", " + to_string(autosaves) + (autosaves == 1 ? " autosave" : " autosaves");
		if (segment.eligibleRLBot)
			contents += ", RLBot export";

		return contents + ", and its saved opponents and skill benchmarks unless a segment trained from it remains";
	}

	fs::path CheckpointsRootOf(const RocketForge::SegmentVersionSummary& segment) {
		return fs::path(segment.rootPath) / BuildStorage::CHECKPOINTS_FOLDER_NAME;
	}

	/** Maps a refused or declined confirmation to its exit code; nothing is changed for either. */
	int ExitCodeFor(ConfirmResult result, ostream& out)
	{
		if (result == ConfirmResult::RefusedNonInteractive)
			return 2;

		out << "Cancelled. Nothing was changed.\n";

		return 1;
	}

	struct PrunePlanEntry {
		RocketForge::SegmentVersionSummary segment;
		size_t checkpointsToRemove = 0;
	};

	vector<PrunePlanEntry> PlanPrune(const BuildTarget& target, const CliArgs& args)
	{
		vector<RocketForge::SegmentVersionSummary> segments;
		if (args.Has("--all")) {
			const bool includeInactive = true;
			segments = ListBuildVersions(target.agentName, target.buildName, {}, includeInactive);
		} else {
			segments.push_back(ResolveSegment(args, target.agentName, target.buildName));
		}

		vector<PrunePlanEntry> plan;

		for (const RocketForge::SegmentVersionSummary& segment : segments) {
			PrunePlanEntry entry;
			entry.segment = segment;
			entry.checkpointsToRemove =
				RocketForge::CheckpointFolders::GetCheckpointFoldersToPrune(CheckpointsRootOf(segment), CHECKPOINTS_TO_KEEP).size();
			plan.push_back(entry);
		}

		return plan;
	}

	string DescribePrunePlan(const vector<PrunePlanEntry>& plan)
	{
		ostringstream text;
		text << "Prune checkpoints, keeping the newest of each segment:\n";

		for (const PrunePlanEntry& entry : plan) {
			const size_t total = entry.checkpointsToRemove + CHECKPOINTS_TO_KEEP;

			if (entry.checkpointsToRemove == 0)
				text << "  " << entry.segment.id << "  skipped (nothing beyond the newest checkpoint)\n";
			else
				text << "  " << entry.segment.id << "  remove " << entry.checkpointsToRemove << " of " << CheckpointCount(total) << "\n";
		}

		return text.str();
	}

	const char* const DELETE_SEGMENT_USAGE =
		"Usage: ForgeConsoleTrainer delete-segment --segment <id> [options]\n"
		"\n"
		"Permanently deletes one segment, its checkpoints and its RLBot export. Asks to confirm.\n"
		"Also deletes its saved opponents and skill benchmarks, unless a segment trained from it remains.\n"
		"\n"
		"Options:\n"
		"  --segment <id>    Segment to delete (required; see `list segments`)\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --build <name>    Build (default: the build in the preset's settings file)\n"
		"  --file <path>     forge_settings.json that names the default build\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --yes             Skip the confirmation (required when stdin is not a terminal)\n"
		"\n"
		"Refuses while a trainer holds the build.\n";

	const char* const PRUNE_USAGE =
		"Usage: ForgeConsoleTrainer prune (--segment <id> | --all) [options]\n"
		"\n"
		"Deletes every checkpoint of a segment except the newest, keeping its metadata. Asks to confirm.\n"
		"\n"
		"Options:\n"
		"  --segment <id>    Segment to prune\n"
		"  --all             Prune every segment of the build\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --build <name>    Build (default: the build in the preset's settings file)\n"
		"  --file <path>     forge_settings.json that names the default build\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --yes             Skip the confirmation (required when stdin is not a terminal)\n"
		"\n"
		"Refuses while a trainer holds the build.\n";

	const char* const EXPORT_RLBOT_USAGE =
		"Usage: ForgeConsoleTrainer export-rlbot [options]\n"
		"\n"
		"Exports a segment into a self-contained RLBot folder, or with --remove deletes that export.\n"
		"Pass one or more --route options to export a multi-mode RLBot bot that picks a model by game mode and team size.\n"
		"\n"
		"Options:\n"
		"  --segment <id>              Segment to export (default: the build's active segment)\n"
		"  --route <mode:teams=seg>    Repeatable route (e.g. Soccar:1v1=V1:v1.00, 1vX=v1.01, Hoops:2v2=Hoops:v1.00)\n"
		"  --default-segment <seg>     Fallback segment for multi-mode exports (<build>:<id> or <id>)\n"
		"  --name <name>               Bot name for a multi-mode export (or to remove with --remove)\n"
		"  --remove                    Remove the segment's (or --name's multi-mode) RLBot export instead\n"
		"  --agent <name>              Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --build <name>              Build (default: the build in the preset's settings file)\n"
		"  --file <path>               forge_settings.json that names the default build\n"
		"  --preset <name>             Preset to use: main (forge_settings.json) or a file in presets/ "
		"(default: GUI-selected, else main)\n";

	const char* const EXPORT_SUBMITTAL_USAGE =
		"Usage: ForgeConsoleTrainer export-submittal --out <folder> [options]\n"
		"\n"
		"Packages a segment (or multi-mode --route set) for Bob the Bot Builder inside the output folder "
		"and prints the package path on stdout.\n"
		"\n"
		"Options:\n"
		"  --out <folder>              Parent folder the package is created in (required)\n"
		"  --overwrite                 Replace an existing package\n"
		"  --device <name>             cpu (default; the only device the RLBot bot pack builds) or gpu\n"
		"  --segment <id>              Segment to package (default: the build's active segment)\n"
		"  --route <mode:teams=seg>    Repeatable route (e.g. Soccar:1v1=V1:v1.00, 1vX=v1.01, Hoops:2v2=Hoops:v1.00)\n"
		"  --default-segment <seg>     Fallback segment for multi-mode exports (<build>:<id> or <id>)\n"
		"  --agent <name>              Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --build <name>              Build (default: the build in the preset's settings file)\n"
		"  --file <path>               forge_settings.json that names the default build\n"
		"  --preset <name>             Preset to use: main (forge_settings.json) or a file in presets/ "
		"(default: GUI-selected, else main)\n";

	const char* const UPGRADE_SAVES_USAGE =
		"Usage: ForgeConsoleTrainer upgrade-saves [<folder>] [options]\n"
		"\n"
		"Converts saves from an older RocketForge to this build's format and marks the folder with it.\n"
		"<folder> is an agent's Models folder, or a model folder outside one, such as a copied RLBot folder.\n"
		"Each file it changes is copied first into a backup folder beside <folder>, which it names when done.\n"
		"Saves it can't keep, such as recent policy versions without compatibility records, move into the backup.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent whose Models folder to convert when no folder is given\n"
		"                    (default: the GUI-selected agent, else example-agent)\n"
		"\n"
		"Refuses while a trainer holds one of the folder's builds.\n";

	string TrimCliText(const string& text) {
		const size_t first = text.find_first_not_of(" \t\r\n");
		if (first == string::npos)
			return {};

		const size_t last = text.find_last_not_of(" \t\r\n");
		return text.substr(first, last - first + 1);
	}

	ExportSegmentRef ParseCliSegmentRef(const string& raw, const string& defaultBuild) {
		const string trimmed = TrimCliText(raw);
		const size_t colon = trimmed.find(':');

		if (colon == string::npos) {
			if (trimmed.empty())
				throw CliUsageError("segment reference cannot be empty");
			return ExportSegmentRef{defaultBuild, trimmed};
		}

		if (trimmed.find(':', colon + 1) != string::npos)
			throw CliUsageError("invalid segment reference '" + raw + "'; expected <build>:<segment> or <segment>");

		const string build = TrimCliText(trimmed.substr(0, colon));
		const string segment = TrimCliText(trimmed.substr(colon + 1));
		if (build.empty() || segment.empty())
			throw CliUsageError("invalid segment reference '" + raw + "'; expected <build>:<segment> or <segment>");

		return ExportSegmentRef{build, segment};
	}

	MultiModeExportRoute ParseCliRouteSpec(const string& raw, const string& defaultBuild) {
		const size_t eq = raw.find('=');

		if (eq == string::npos || eq == 0 || eq + 1 >= raw.size()) {
			throw CliUsageError(
				"invalid --route '" + raw + "'; expected [<mode>:]<teamSizes>=<build:segment|segment> (e.g. Soccar:1v1=V1:v1.00)"
			);
		}

		const string matcherPart = TrimCliText(raw.substr(0, eq));
		const string segmentPart = raw.substr(eq + 1);

		MultiModeExportRoute route = {};
		route.segment = ParseCliSegmentRef(segmentPart, defaultBuild);

		string teamText = matcherPart;
		const size_t colon = matcherPart.find(':');

		if (colon != string::npos) {
			const string modeText = TrimCliText(matcherPart.substr(0, colon));
			teamText = TrimCliText(matcherPart.substr(colon + 1));

			string loweredMode = modeText;
			for (char& ch : loweredMode)
				ch = static_cast<char>(tolower(static_cast<unsigned char>(ch)));

			if (!loweredMode.empty() && loweredMode != "any" && loweredMode != "*") {
				RocketSim::GameMode mode = RocketSim::GameMode::SOCCAR;
				if (!TryParseGameMode(modeText, mode))
					throw CliUsageError("unknown game mode '" + modeText + "' in --route '" + raw + "'");
				route.gameMode = mode;
			}
		}

		RLBotTeamSizePattern pattern = {};
		string patternError;
		if (!RLBotTeamSizePattern::TryParse(teamText, pattern, &patternError))
			throw CliUsageError("invalid team size pattern in --route '" + raw + "': " + patternError);

		route.ownTeamSize = pattern.ownTeamSize;
		route.otherTeamSize = pattern.otherTeamSize;

		return route;
	}

	void ValidateCliMultiModeSpec(const string& agentName, const MultiModeExportSpec& spec) {
		const fs::path modelsRoot = ResolveAgentModelsFolder(agentName);
		vector<string> knownBuilds;
		for (const BuildSummary& summary : ListAgentBuilds(agentName))
			knownBuilds.push_back(summary.buildName);

		auto validateRef = [&](const ExportSegmentRef& ref) {
			RequireKnownName("build", ref.buildName, knownBuilds, "list builds --agent " + agentName);

			BuildStorage storage(modelsRoot, ref.buildName);
			vector<string> knownSegments;
			for (const TrainingSegmentMetadata& segment : storage.ListSegments())
				knownSegments.push_back(segment.segmentId);

			RequireKnownName("segment", ref.versionId, knownSegments, "list segments --agent " + agentName + " --build " + ref.buildName);
		};

		validateRef(spec.defaultSegment);

		for (const MultiModeExportRoute& route : spec.routes) {
			validateRef(route.segment);

			const int requiredMax = std::max(route.ownTeamSize, route.otherTeamSize);
			if (requiredMax <= 0)
				continue;

			BuildStorage storage(modelsRoot, route.segment.buildName);
			const optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(route.segment.versionId);
			if (!segment)
				continue;

			const fs::path setupPath = storage.SegmentRoot(segment->folderName) / TrainingSetupSnapshot::FILE_NAME;
			const optional<TrainingSetupSnapshot> saved = LoadExistingTrainingSetupSnapshot(setupPath);

			if (saved && saved->agentSetup && requiredMax > saved->agentSetup->maxTeamSize) {
				const RLBotTeamSizePattern pattern{route.ownTeamSize, route.otherTeamSize};
				throw CliUsageError(
					"route " + pattern.Format() + " targets " + route.segment.buildName + ":" + route.segment.versionId +
					", whose saved max_team_size is " + to_string(saved->agentSetup->maxTeamSize)
				);
			}
		}
	}

	MultiModeExportSpec BuildCliMultiModeSpec(const CliArgs& args, const string& defaultBuild) {
		MultiModeExportSpec spec = {};
		for (const string& routeText : args.GetAll("--route"))
			spec.routes.push_back(ParseCliRouteSpec(routeText, defaultBuild));

		if (const optional<string> explicitDefault = args.Get("--default-segment"))
			spec.defaultSegment = ParseCliSegmentRef(*explicitDefault, defaultBuild);
		else if (const optional<string> segmentArg = args.Get("--segment"))
			spec.defaultSegment = ExportSegmentRef{defaultBuild, *segmentArg};
		else if (!spec.routes.empty())
			spec.defaultSegment = spec.routes.front().segment;
		else
			throw CliUsageError("--default-segment or --route is required for multi-mode export");

		return spec;
	}
}

int RocketForge::Cli::RunDeleteSegmentCommand(const CliArgs& args, bool interactive, istream& in, ostream& out)
{
	if (!args.Get("--segment").has_value())
		throw CliUsageError("--segment is required: deleting has no default segment. Run `ForgeConsoleTrainer list segments`");

	const BuildTarget target = ResolveBuildTarget(args);
	ResolveSegment(args, target.agentName, target.buildName);

	const unique_ptr<TrainingBuildLock> lock = LockAgentBuild(target.agentName, target.buildName);

	// Read again under the lock: a trainer may have written checkpoints before the lock was free.
	const RocketForge::SegmentVersionSummary segment = ResolveSegment(args, target.agentName, target.buildName);
	const unique_ptr<TrainingStage> stage = CreateStageFor(target, segment);

	PrintResolved(out, { { "agent", target.agentName }, { "build", target.buildName }, { "segment", segment.id } });

	const string summary =
		"Delete segment " + segment.id + " (" + segment.stageName + ", " + DescribeSegmentContents(segment) + ") at " + segment.rootPath + "?";
	const ConfirmResult confirmed = ConfirmDestructive(summary, args.Has("--yes"), interactive, in, out);
	if (confirmed != ConfirmResult::Confirmed)
		return ExitCodeFor(confirmed, out);

	DeleteVersion(stage.get(), segment.id);
	out << "Deleted segment " << segment.id << ".\n";

	return 0;
}

int RocketForge::Cli::RunDeleteSegmentCommand(const CliArgs& args)
{
	return RunDeleteSegmentCommand(args, StdinIsInteractive(), cin, cerr);
}

int RocketForge::Cli::RunPruneCommand(const CliArgs& args, bool interactive, istream& in, ostream& out)
{
	if (args.Has("--all") == args.Get("--segment").has_value())
		throw CliUsageError("give exactly one of --segment <id> or --all");

	const BuildTarget target = ResolveBuildTarget(args);
	if (args.Get("--segment").has_value())
		ResolveSegment(args, target.agentName, target.buildName);

	const unique_ptr<TrainingBuildLock> lock = LockAgentBuild(target.agentName, target.buildName);

	vector<PrunePlanEntry> plan = PlanPrune(target, args);

	// Every stage is created before anything is removed, so an unregistered one fails before a partial prune.
	vector<unique_ptr<TrainingStage>> stages;
	for (const PrunePlanEntry& entry : plan) {
		if (entry.checkpointsToRemove > 0)
			stages.push_back(CreateStageFor(target, entry.segment));
	}

	PrintResolved(out, { { "agent", target.agentName }, { "build", target.buildName } });

	if (stages.empty()) {
		if (args.Has("--all"))
			out << "Nothing to prune: every segment has at most one checkpoint.\n";
		else
			out << "Nothing to prune: segment " << plan.front().segment.id << " has at most one checkpoint.\n";

		return 0;
	}

	const ConfirmResult confirmed = ConfirmDestructive(DescribePrunePlan(plan), args.Has("--yes"), interactive, in, out);
	if (confirmed != ConfirmResult::Confirmed)
		return ExitCodeFor(confirmed, out);

	size_t stageIndex = 0;
	for (const PrunePlanEntry& entry : plan) {
		if (entry.checkpointsToRemove == 0)
			continue;

		PruneVersionModels(stages[stageIndex++].get(), entry.segment.id);
		out << "Pruned " << entry.segment.id << ": removed " << CheckpointCount(entry.checkpointsToRemove) << ".\n";
	}

	return 0;
}

int RocketForge::Cli::RunPruneCommand(const CliArgs& args)
{
	return RunPruneCommand(args, StdinIsInteractive(), cin, cerr);
}

int RocketForge::Cli::RunExportRlbotCommand(const CliArgs& args)
{
	const vector<string> routeArgs = args.GetAll("--route");
	const bool isMultiMode = !routeArgs.empty() || args.Get("--default-segment").has_value() || args.Get("--name").has_value();

	if (isMultiMode) {
		const bool removing = args.Has("--remove");

		if (removing) {
			if (!args.Get("--name").has_value())
				throw CliUsageError("--name is required with --remove when removing a multi-mode RLBot export");
			if (!routeArgs.empty() || args.Get("--default-segment").has_value() || args.Get("--segment").has_value())
				throw CliUsageError("--remove --name cannot be combined with --route, --default-segment, or --segment");

			const string agentName = ResolveAgent(args);
			const string exportName = *args.Get("--name");
			PrintResolved(cerr, {{"agent", agentName}, {"name", exportName}});

			if (!RemoveMultiModeRLBotExport(agentName, exportName))
				throw CliRuntimeError("no multi-mode RLBot export named '" + exportName + "' found for " + agentName);

			cout << "Removed multi-mode RLBot export '" << exportName << "'.\n";

			return 0;
		}

		const BuildTarget target = ResolveBuildTarget(args);
		const string exportName = args.Get("--name").value_or(target.agentName + " Multi-Mode");
		const MultiModeExportSpec spec = BuildCliMultiModeSpec(args, target.buildName);
		ValidateCliMultiModeSpec(target.agentName, spec);
		PrintResolved(cerr, {{"agent", target.agentName}, {"name", exportName}, {"routes", to_string(spec.routes.size())}});

		const LocalMultiModeRLBotExportInfo info = ExportMultiModeToRLBot(target.agentName, exportName, spec);
		cout << "Exported multi-mode RLBot bot '" << info.botName << "' to " << info.exportRoot.string() << ".\n";

		return 0;
	}

	const BuildTarget target = ResolveBuildTarget(args);
	ResolveSegment(args, target.agentName, target.buildName);

	// Both directions rewrite segment.json, so they wait for any trainer to release the build.
	const unique_ptr<TrainingBuildLock> lock = LockAgentBuild(target.agentName, target.buildName);

	const RocketForge::SegmentVersionSummary segment = ResolveSegment(args, target.agentName, target.buildName);

	PrintResolved(cerr, { { "agent", target.agentName }, { "build", target.buildName }, { "segment", segment.id } });

	const bool removing = args.Has("--remove");
	if (!removing && !BuildStorage::LatestSegmentCheckpointIn(segment.rootPath).has_value())
		throw CliRuntimeError("segment " + segment.id + " has no checkpoints to export");

	if (removing) {
		RemoveVersionFromRLBot(target.agentName, target.buildName, segment.id);
		cout << "Removed the RLBot export of " << segment.id << ".\n";
	} else {
		ExportVersionToRLBot(target.agentName, target.buildName, segment.id);
		cout << "Exported " << segment.id << " for RLBot.\n";
	}

	return 0;
}

int RocketForge::Cli::RunUpgradeSavesCommand(const CliArgs& args, ostream& out) {
	fs::path root;

	if (!args.Positionals().empty()) {
		if (args.Get("--agent"))
			throw CliUsageError("give a folder or --agent, not both");
		root = args.Positionals()[0];
	} else {
		const string agentName = ResolveAgent(args);
		root = ResolveAgentModelsFolder(agentName);
		PrintResolved(out, {{"agent", agentName}});
	}

	if (!fs::is_directory(root))
		throw CliUsageError("no folder to convert at " + root.string());

	const vector<unique_ptr<TrainingBuildLock>> locks = LockAllBuilds(root);
	SaveConversionReport report;

	try {
		report = ConvertSaves(root);
	} catch (const invalid_argument& error) {
		// A folder inside another save root is the caller's mistake, so it exits as a usage error.
		throw CliUsageError(error.what());
	}

	if (report.AlreadyCurrent()) {
		out << report.root.string() << " is already in save format " << report.toVersion.ToString() << ".\n";
		return 0;
	}

	for (const string& file : report.changedFiles)
		out << "  converted " << file << "\n";
	for (const string& moved : report.movedAside)
		out << "  moved aside " << moved << "\n";

	out << "Converted " << report.root.string() << " from save format " << report.fromVersion.ToString() << " to "
		<< report.toVersion.ToString() << ".\n";
	if (!report.backupFolder.empty())
		out << "Originals of the changed files: " << report.backupFolder.string() << "\n";
	for (const fs::path& folder : report.earlierBackupFolders)
		out << "Originals from an earlier conversion that didn't finish: " << folder.string() << "\n";
	return 0;
}

int RocketForge::Cli::RunExportSubmittalCommand(const CliArgs& args)
{
	const optional<string> outputParent = args.Get("--out");
	if (!outputParent.has_value())
		throw CliUsageError("--out is required: the folder the package is created in");

	const string device = args.Get("--device").value_or("cpu");
	if (device != "cpu" && device != "gpu")
		throw CliUsageError("--device must be cpu or gpu, not '" + device + "'");

	const BuildTarget target = ResolveBuildTarget(args);
	const bool useGPU = device == "gpu";
	const vector<string> routeArgs = args.GetAll("--route");

	if (!routeArgs.empty() || args.Get("--default-segment").has_value()) {
		const MultiModeExportSpec spec = BuildCliMultiModeSpec(args, target.buildName);
		ValidateCliMultiModeSpec(target.agentName, spec);
		PrintResolved(cerr, {{"agent", target.agentName}, {"routes", to_string(spec.routes.size())}, {"device", device}});

		const SubmittalExportResult result =
			ExportMultiModeForSubmittal(target.agentName, spec, fs::path(*outputParent), useGPU, args.Has("--overwrite"));
		cout << result.packageRoot.string() << "\n";

		return 0;
	}

	const RocketForge::SegmentVersionSummary segment = ResolveSegment(args, target.agentName, target.buildName);

	PrintResolved(cerr, { { "agent", target.agentName }, { "build", target.buildName }, { "segment", segment.id }, { "device", device } });

	const SubmittalExportResult result =
		ExportVersionForSubmittal(target.agentName, target.buildName, segment.id, fs::path(*outputParent), useGPU, args.Has("--overwrite"));
	cout << result.packageRoot.string() << "\n";

	return 0;
}

vector<CliCommand> RocketForge::Cli::ModelCommands()
{
	CliOptionSpec buildOptions;
	buildOptions.valueOptions = { "--agent", "--build", "--segment", "--file", "--preset" };

	CliCommand deleteSegment;
	deleteSegment.name = "delete-segment";
	deleteSegment.group = "Models";
	deleteSegment.summary = "Permanently deletes a segment and its checkpoints";
	deleteSegment.usage = DELETE_SEGMENT_USAGE;
	deleteSegment.options = buildOptions;
	deleteSegment.options.switches = { "--yes" };
	deleteSegment.run = [](const CliArgs& args) { return RunDeleteSegmentCommand(args); };

	CliCommand prune;
	prune.name = "prune";
	prune.group = "Models";
	prune.summary = "Deletes all but the newest checkpoint of a segment, or of every segment";
	prune.usage = PRUNE_USAGE;
	prune.options = buildOptions;
	prune.options.switches = { "--all", "--yes" };
	prune.run = [](const CliArgs& args) { return RunPruneCommand(args); };

	CliCommand exportRlbot;
	exportRlbot.name = "export-rlbot";
	exportRlbot.group = "Models";
	exportRlbot.summary = "Exports a segment (or multi-mode routes) into a self-contained RLBot folder, or removes the export";
	exportRlbot.usage = EXPORT_RLBOT_USAGE;
	exportRlbot.options = buildOptions;
	exportRlbot.options.valueOptions.push_back("--default-segment");
	exportRlbot.options.valueOptions.push_back("--name");
	exportRlbot.options.multiValueOptions.push_back("--route");
	exportRlbot.options.switches = { "--remove" };
	exportRlbot.run = RunExportRlbotCommand;

	CliCommand exportSubmittal;
	exportSubmittal.name = "export-submittal";
	exportSubmittal.group = "Models";
	exportSubmittal.summary = "Packages a segment (or multi-mode routes) for Bob the Bot Builder";
	exportSubmittal.usage = EXPORT_SUBMITTAL_USAGE;
	exportSubmittal.options = buildOptions;
	exportSubmittal.options.valueOptions.push_back("--out");
	exportSubmittal.options.valueOptions.push_back("--device");
	exportSubmittal.options.valueOptions.push_back("--default-segment");
	exportSubmittal.options.multiValueOptions.push_back("--route");
	exportSubmittal.options.switches = { "--overwrite" };
	exportSubmittal.run = RunExportSubmittalCommand;

	CliCommand upgradeSaves;
	upgradeSaves.name = "upgrade-saves";
	upgradeSaves.group = "Models";
	upgradeSaves.summary = "Converts saves from an older RocketForge to this build's format";
	upgradeSaves.usage = UPGRADE_SAVES_USAGE;
	upgradeSaves.options.valueOptions = {"--agent"};
	upgradeSaves.options.maxPositionals = 1;
	upgradeSaves.run = [](const CliArgs& args) { return RunUpgradeSavesCommand(args, cout); };

	return {deleteSegment, prune, exportRlbot, exportSubmittal, upgradeSaves};
}
