#pragma once

#include "Common/ModelCatalog.h"
#include "ParamTestOverrideEditor.h"

#include <Settings/ForgeSettings.h>

#include <QHash>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class AgentComboBox;
class TimestepSpinBox;
class QCheckBox;
class QComboBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QRadioButton;
class QSpinBox;
class QTimer;
class QToolButton;
class QVBoxLayout;

/**
 * Edits the agent's param-test presets: the start, the shared chain, and the arms with their progress.
 * Every edit is saved to the preset's file; running one is requested through RunRequested.
 */
class ParamTestingWidget : public QWidget
{
	Q_OBJECT
public:
	explicit ParamTestingWidget(QWidget* parent = nullptr);
	~ParamTestingWidget() override;

	/** Loads the preset's file, saving any pending edit of the previous one first. A queue preset shows "not a param test". */
	void SetPreset(const QString& agentName, const QString& presetName);

	/** The loaded preset with the editor's param test, already expanded into stages. */
	RocketForgeTraining::ForgeSettings CurrentSettings() const;

	/**
	 * The preset a training run is using; it shows read-only. Empty names mean no run.
	 * Ending the run reloads the preset from disk only when the shown preset was the running one.
	 */
	void SetRunningPreset(const QString& agentName, const QString& presetName);

	/** Called once the running preset's run holds its build's writer lock; the other presets of that build then save without it. */
	void SetRunHoldsBuildLock();

	/** Another run (training, benchmark, debug, sync) holds the machine, so Run is disabled; editing stays allowed. */
	void SetExternalRunActive(bool active);

	/** A running model benchmark keeps its own setup, so Set Up Benchmark is disabled meanwhile. */
	void SetBenchmarkRunning(bool running);

	/** Switch to the training agent unless a run holds the selection. */
	void FollowTrainingAgent(const QString& agentName);
	void SetColorsEnabled(bool enabled);

	/** Saves a pending edit now. Returns false and sets error when the save was refused. */
	bool FlushPendingSave(QString* error = nullptr);

	/** Re-reads agentName's preset list after its files changed elsewhere. A shown preset whose file is gone is dropped unsaved. */
	void RefreshPresets(const QString& agentName);

	/** oldName's file was renamed to newName elsewhere; a widget showing or remembering oldName follows it. */
	void PresetRenamed(const QString& agentName, const QString& oldName, const QString& newName);

	/**
	 * Re-reads the shown preset and its build after another process rewrote them, as a pull does.
	 * A pending edit is saved first; when that save is refused, the edit stays and nothing is reloaded.
	 */
	void ReloadShownPreset();

	bool RunBenchmarkAfter() const;

	/**
	 * A param test run completed. With its benchmark setup written, saves the games per mode into it,
	 * emits BenchmarkSetupReady, and emits BenchmarkRunRequested when "run benchmark after" is checked.
	 */
	void RunCompleted(bool benchmarkSetupWritten, const QString& benchmarkSetupError);

signals:
	void RunRequested(QString agentName, QString presetName);
	void BenchmarkSetupReady();
	void BenchmarkRunRequested();

	/** A preset was added to agentName's presets folder. */
	void PresetsChanged(QString agentName);

	/** An edit or progress reset of presetName was written to its file. */
	void PresetSaved(QString agentName, QString presetName);

private:
	friend class TrainingDashboardTests;

	struct ChainRow {
		QGroupBox* group = nullptr;
		QComboBox* stageCombo = nullptr;
		TimestepSpinBox* targetSpin = nullptr;
		QLabel* modsLabel = nullptr;
		QToolButton* detailsButton = nullptr;
		ParamTestOverrideEditor* overridesEditor = nullptr;
	};

	struct ArmRow {
		QGroupBox* group = nullptr;
		QLineEdit* nameEdit = nullptr;
		QLineEdit* notesEdit = nullptr;
		QLabel* stateLabel = nullptr;
		QLabel* segmentsLabel = nullptr;
		QLabel* modsLabel = nullptr;
		QToolButton* detailsButton = nullptr;
		QPushButton* resetButton = nullptr;
		ParamTestOverrideEditor* overridesEditor = nullptr;
	};

	/**************** Preset selection ****************/
	void OnAgentChanged(const QString& agentName);
	void OnPresetComboChanged(int index);
	void OnNewPresetClicked();
	void RefreshPresetCombo();
	void LoadPreset(const QString& agentName, const QString& presetName);

	/** Writes a new param-test preset (start new, empty chain, one "baseline" arm) and selects it. */
	bool CreateParamTestPreset(const QString& presetName, QString* error);

	/**************** Start pickers ****************/
	void RefreshStartPickers();
	void RefreshStartStageCombo();
	void RefreshStartSegmentCombo();
	void OnStartModeToggled();
	void OnBuildChanged();
	void OnStartSegmentChanged();
	QString CurrentStartSegmentId() const;
	uint64_t StartSegmentTimesteps() const;

	/**************** Chain and arms ****************/
	void RebuildRows();
	void BuildChainRow(int index);
	void BuildArmRow(int index);
	void AddChainStage();
	void AddArm();
	void FillChainTargets();
	QStringList CompatibleStageNames() const;
	QStringList ChainStageNames() const;
	const std::vector<OverrideChoice>& OverrideChoicesFor(const QStringList& stageNames);

	/**************** Model state ****************/
	RocketForgeTraining::ParamTestSettings& EditedParamTest();
	bool IsParamTestLoaded() const;
	bool IsReadOnly() const;

	/** Schedules a save and refreshes validation and arm status. */
	void OnModelEdited();
	void Revalidate();
	void RefreshArmStatus();
	void UpdateInputState();
	/**
	 * Writes settings to the preset's file under the build lock, first taking the file's arm bookkeeping into settings,
	 * then resetting resetArmName's progress when given (empty resets every arm). Returns false and sets error on failure.
	 * Refuses when the file is gone, since only CreateParamTestPreset may create one.
	 */
	bool WriteSettings(RocketForgeTraining::ForgeSettings& settings, const std::optional<std::string>& resetArmName, QString* error);

	/** Writes the edited preset. Returns false and sets error when the save was refused. */
	bool SaveEdits(QString* error);
	void SetStatus(const QString& text, bool isError = false);

	/**************** Actions ****************/
	void OnRunClicked();
	void OnResetAllClicked();
	void OnResetArmClicked(int armIndex);
	void OnSetUpBenchmarkClicked();

	/** Clears the progress of one arm, or of every arm when armName is empty, and saves. Returns false and sets error on failure. */
	bool ResetProgressNow(const QString& armName, QString* error);

	/** Writes the finished arms into the benchmark setup at m_benchmarkSettingsPath. Returns false and sets error on failure. */
	bool SetUpBenchmarkNow(QString* error);

	/** Writes the games-per-mode spin into the benchmark setup. Returns false and sets error on failure. */
	bool SaveBenchmarkGamesPerMode(QString* error);

	AgentComboBox* m_agentCombo = nullptr;
	QComboBox* m_presetCombo = nullptr;
	QPushButton* m_newPresetButton = nullptr;
	QLabel* m_noticeLabel = nullptr;

	QGroupBox* m_startGroup = nullptr;
	QRadioButton* m_startFreshRadio = nullptr;
	QRadioButton* m_startSegmentRadio = nullptr;
	QComboBox* m_buildCombo = nullptr;
	QComboBox* m_startStageCombo = nullptr;
	QComboBox* m_startSegmentCombo = nullptr;

	QGroupBox* m_chainGroup = nullptr;
	QVBoxLayout* m_chainListLayout = nullptr;
	QPushButton* m_addChainButton = nullptr;
	TimestepSpinBox* m_targetStepSpin = nullptr;
	QPushButton* m_fillTargetsButton = nullptr;

	QGroupBox* m_armsGroup = nullptr;
	QVBoxLayout* m_armListLayout = nullptr;
	QPushButton* m_addArmButton = nullptr;

	QCheckBox* m_runBenchmarkCheck = nullptr;
	QSpinBox* m_benchmarkGamesSpin = nullptr;
	QPushButton* m_setupBenchmarkButton = nullptr;
	QLabel* m_validationLabel = nullptr;
	QPushButton* m_runButton = nullptr;
	QPushButton* m_resetAllButton = nullptr;
	QLabel* m_statusLabel = nullptr;
	QTimer* m_saveDebounceTimer = nullptr;

	std::vector<ChainRow> m_chainRows;
	std::vector<ArmRow> m_armRows;
	std::vector<bool> m_chainExpanded;
	std::vector<bool> m_armExpanded;

	std::shared_ptr<const ModelCatalogSnapshot> m_catalog;
	std::map<QString, std::vector<OverrideChoice>> m_overrideChoices;

	QString m_agentName;
	QString m_presetName;
	QHash<QString, QString> m_presetByAgent;

	/** The preset file as loaded; its stages are re-expanded from paramTest whenever settings are read. */
	std::optional<RocketForgeTraining::ForgeSettings> m_settings;
	QString m_loadError;

	QString m_runningAgent;
	QString m_runningPreset;

	/** The running preset's build folder once its run in this process holds the writer lock; empty otherwise. */
	std::filesystem::path m_runningBuildRoot;
	bool m_externalRunActive = false;
	bool m_benchmarkRunning = false;
	QStringList m_validationErrors;
	std::filesystem::path m_benchmarkSettingsPath;
};
