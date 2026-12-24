#pragma once

#include <QDialog>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <RocketSim/GameMode.h>
#include <TrainingSetup/MultiModeExportConfig.h>
#include <TrainingSetup/SubmittalExport/SubmittalExport.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

class QCheckBox;
class QComboBox;
class QDialogButtonBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;

/** One saved training segment available as a target in a multi-mode RLBot export. */
struct ExportSegmentChoice {
	std::string buildName;
	std::string versionId;
	std::string stageName;
	uint64_t latestTimesteps = 0;
	RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;
	int maxTeamSize = 3;
	std::string displayLabel;
};

/**
 * Reusable editor for mapping (game mode, team sizes) rows to saved segments plus a fallback model.
 */
class RLBotModeRoutingWidget : public QWidget {
	Q_OBJECT

public:
	RLBotModeRoutingWidget(
		const std::vector<ExportSegmentChoice>& availableSegments,
		const std::vector<RocketForgeTraining::ExportSegmentRef>& initialSelected,
		QWidget* parent = nullptr
	);

	/**
	 * Replaces the fallback model and route table rows with an existing export specification.
	 * Returns descriptions of any referenced segments missing from the available segment list.
	 */
	QStringList LoadSpec(const RocketForgeTraining::MultiModeExportSpec& spec);

	/** Appends one editable route row to the table. */
	void AddRouteRow(
		std::optional<RocketSim::GameMode> mode,
		const QString& teamSizes,
		const RocketForgeTraining::ExportSegmentRef& segment
	);

	/** Builds a MultiModeExportSpec from the current UI values. */
	RocketForgeTraining::MultiModeExportSpec BuildSpec() const;

	/**
	 * Validates the fallback selection and every route row.
	 * Writes a user-facing message into errorOut when validation fails.
	 */
	bool Validate(QString& errorOut) const;

	/** Number of mode route rows currently shown in the table. */
	int RouteRowCount() const;

	/** Non-empty warning text when LoadSpec encountered missing segments. */
	QString MissingSegmentsWarning() const;

private:
	int FindSegmentIndex(const RocketForgeTraining::ExportSegmentRef& ref) const;
	QComboBox* CreateSegmentCombo(const RocketForgeTraining::ExportSegmentRef& selected) const;
	QComboBox* CreateGameModeCombo(std::optional<RocketSim::GameMode> selected) const;
	QComboBox* CreateTeamSizesCombo(const QString& initialPattern) const;
	void PopulateInitialRoutes(const std::vector<RocketForgeTraining::ExportSegmentRef>& initialSelected);

	std::vector<ExportSegmentChoice> m_availableSegments;
	QComboBox* m_defaultSegmentCombo = nullptr;
	QTableWidget* m_routesTable = nullptr;
	QLabel* m_missingSegmentsLabel = nullptr;
	QPushButton* m_addRouteButton = nullptr;
};

/** Dialog for exporting or managing a local multi-mode RLBot bot in Models/rlbot_multi_mode/. */
class RLBotMultiModeExportDialog : public QDialog {
	Q_OBJECT

public:
	RLBotMultiModeExportDialog(
		const QString& agentName,
		const std::vector<ExportSegmentChoice>& availableSegments,
		const std::vector<RocketForgeTraining::ExportSegmentRef>& initialSelected,
		const std::vector<RocketForgeTraining::LocalMultiModeRLBotExportInfo>& existingExports,
		QWidget* parent = nullptr
	);

	/** Export name entered by the user. */
	QString ExportName() const;

	/** Multi-mode routing specification configured in the dialog. */
	RocketForgeTraining::MultiModeExportSpec ExportSpec() const;

	/** Non-empty when the user confirmed removal of an existing multi-mode export. */
	QString RemovedExportName() const { return m_removedExportName; }

	/** The embedded model-routing editor. */
	RLBotModeRoutingWidget* RoutingWidget() const { return m_routingWidget; }

	/** Selector for loading an existing local multi-mode export, or null when none exist. */
	QComboBox* ExistingExportCombo() const { return m_existingCombo; }

private:
	void OnExistingExportChanged(int index);
	void OnRemoveExistingClicked();
	void OnAcceptClicked();

	QString m_defaultExportName;
	RocketForgeTraining::MultiModeExportSpec m_initialSpec = {};
	std::vector<RocketForgeTraining::LocalMultiModeRLBotExportInfo> m_existingExports;
	QComboBox* m_existingCombo = nullptr;
	QPushButton* m_removeExistingBtn = nullptr;
	QLineEdit* m_nameEdit = nullptr;
	RLBotModeRoutingWidget* m_routingWidget = nullptr;
	QString m_removedExportName;
};

/**
 * Dialog for configuring a Bob submittal export.
 * Supports single-model export and opt-in multi-mode model routing.
 */
class SubmittalExportDialog : public QDialog {
	Q_OBJECT

public:
	SubmittalExportDialog(
		const RocketForgeTraining::SubmittalBotMetadata& defaults,
		const std::vector<ExportSegmentChoice>& availableSegments,
		const std::vector<RocketForgeTraining::ExportSegmentRef>& initialSelected,
		bool startInMultiMode,
		QWidget* parent = nullptr
	);

	/** True when multi-mode model routing is enabled. */
	bool IsMultiModeEnabled() const;

	/** Metadata fields edited in the dialog. */
	RocketForgeTraining::SubmittalBotMetadata Metadata() const;

	/** Parent output folder selected by the user. */
	std::filesystem::path OutputParent() const;

	/** Multi-mode routing specification when IsMultiModeEnabled() is true. */
	RocketForgeTraining::MultiModeExportSpec RoutingSpec() const;

	/** Toggles multi-mode routing and resizes the dialog to fit. */
	void SetMultiModeEnabled(bool enabled);

	/** The embedded model-routing editor. */
	RLBotModeRoutingWidget* RoutingWidget() const { return m_routingWidget; }

private:
	void UpdateExportPath();
	void UpdateMultiModeVisibility(bool enabled);
	void OnAcceptClicked();

	QString m_selectedParent;
	bool m_agentIdEdited = false;
	bool m_hasMultipleInitialSegments = false;
	QLineEdit* m_nameEdit = nullptr;
	QLineEdit* m_folderEdit = nullptr;
	QPushButton* m_browseFolderBtn = nullptr;
	QLineEdit* m_agentIdEdit = nullptr;
	QLineEdit* m_developerEdit = nullptr;
	QLineEdit* m_languageEdit = nullptr;
	QLineEdit* m_funFactEdit = nullptr;
	QLineEdit* m_sourceLinkEdit = nullptr;
	QLineEdit* m_tagsEdit = nullptr;
	QPlainTextEdit* m_descriptionEdit = nullptr;
	QCheckBox* m_hivemindCheck = nullptr;
	QCheckBox* m_gpuCheck = nullptr;
	QCheckBox* m_multiModeCheck = nullptr;
	QLabel* m_singleModeSegmentNote = nullptr;
	QGroupBox* m_routingGroup = nullptr;
	RLBotModeRoutingWidget* m_routingWidget = nullptr;
};
