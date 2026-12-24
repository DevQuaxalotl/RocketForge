#pragma once

#include <QWidget>
#include <QStringList>

#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"

#include <optional>

class ElidedLabel;
class QCheckBox;
class QEvent;
class QComboBox;
class TimestepSpinBox;
class TrainOnGroup;
class QFormLayout;
class QFrame;
class QGroupBox;
class QHBoxLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QRadioButton;
class QSpinBox;
class QTextEdit;
class QTimer;
class QToolButton;
class QVBoxLayout;

namespace RocketForge { class TrainingStage; }

/**
 * One row in the training queue. Contains a collapsible body with one segment's settings.
 * The bootstrap section is shown only on a chain start: the first row, or a later row marked "Start fresh here".
 *
 * NOTE: Target total timesteps uses TimestepSpinBox, which stores values in millions internally
 * and auto-scales the display/input to K/M/B/T (e.g. "1.5B", "500M").
 * When converting to/from StageSettings, the value is multiplied/divided by 1,000,000.
 */
class TrainingStageRowWidget : public QWidget
{
	Q_OBJECT
public:
	explicit TrainingStageRowWidget(QWidget* parent = nullptr);

	void SetAgentName(const QString& agentName);
	void SetBuildName(const QString& buildName);
	void SetIsFirstStage(bool first);
	void SetStageNumberPrefixVisible(bool visible);
	void SetStageNumber(int number);

	/** True for a transfer row, whose kind FromStageSettings fixes from the settings' `transfer`. */
	bool IsTransfer() const;

	/** False when the entry names a stage that isn't registered, which the row keeps and shows but can't train. */
	bool HasKnownStage() const;

	RocketForgeTraining::StageSettings ToStageSettings() const;
	void FromStageSettings(const RocketForgeTraining::StageSettings& s);

	void SetReadOnly(bool readOnly);
	void UpdateLiveTotalTimesteps(quint64 currentTotal);
	void UpdateEtaText(const QString& etaText);
	void MarkCompleted(const QString& versionId);
	void SetActive(bool active);

	/** Outlines the row in red while its entry can't be trained as it is. */
	void SetInvalid(bool invalid);
	void RefreshColorMode();
	void UpdateVersionLabel();
	void ClearCreatedIds();

	/** Reports an edit to the notes now, which otherwise waits until typing pauses. */
	void FlushPendingNotes();

	void SetDefaultBranchName(const QString& branchName);
	void SetAvailableBranchNames(const QStringList& branchNames);

	/** What a queue run will do with this row, from PlanQueue; nullopt when the queue could not be planned. */
	void SetPlannedAction(const std::optional<RocketForgeTraining::QueuePlanEntry>& plannedAction);

protected:
	/** Keeps the transfer hint under the target box when the header lays out. */
	bool eventFilter(QObject* watched, QEvent* event) override;

signals:
	void changed();
	void deleteRequested();
	void moveUpRequested();
	void moveDownRequested();

private slots:
	void OnExpandToggled();
	void OnAnyChanged();

private:
	friend class TrainingDashboardTests;

	bool IsChainStart() const;
	void BuildHeader(QHBoxLayout* layout);
	void BuildTransferInfoRow(QVBoxLayout* column);
	void BuildBody();
	void RefreshAvailableStages();

	/** Sets the Static Opponents box from the selected stage, unless the user has set it. */
	void ResolveStaticOpponentsCheck();

	/** Shows the selected stage's warm start, unless the user has set one. */
	void ResolveWarmStart();

	/** Shows a warm start, taking an unset value from the selected stage, without counting it as set by the user. */
	void ShowWarmStart(const std::optional<bool>& enabled, const std::optional<int>& iterations);

	void RefreshLatestSegment();
	void RefreshTeacherBuilds(const QString& savedCheckpoint = {});
	void RefreshTeacherSegments();
	void UpdateBootstrapVisibility();

	/** Shows what a transfer row needs and hides what only a PPO row uses, from m_isTransfer. */
	void UpdateKindVisibility();
	void UpdateStageComboMinimum();
	void UpdateTransferHint();
	void UpdateTeacherSummary();
	void UpdateStagePrefix();

	/** Shows what the row's overrides change next to its stage, or nothing for a row without overrides. */
	void UpdateOverridesTag();
	void UpdateTransferInfoLayout();
	void UpdateVersionGroupVisibility();
	void UpdateBranchControls();

	/** Offers a transfer row the segment its entry already trains, under its own start choice; other rows get none. */
	void RefreshContinuableSegment(const RocketForgeTraining::StageSettings& settings);
	void RefreshVersionsForStage(QComboBox* targetCombo, const QString& stageName);

	/** Selects segmentId in the combo, listing it as missing when the build doesn't have it, so the row never switches to another one. */
	void SelectSavedSegment(QComboBox* combo, const QString& segmentId, const QString& stageName, const QString& branchName);
	void SetVersionPreviewText(const QString& text);
	QString CurrentComboId(const QComboBox* combo) const;
	QString CurrentComboStage(const QComboBox* combo) const;
	QString CurrentComboBranch(const QComboBox* combo) const;
	QString CurrentContinueBranchName() const;
	QString CurrentSelectedBranchName() const;

	QString       m_agentName;
	QString       m_buildName;
	bool          m_isFirstStage = true;
	bool m_isTransfer = false;
	bool m_stagePrefixVisible = true;
	int           m_segmentNumber = 1;
	std::optional<RocketForgeTraining::QueuePlanEntry> m_plannedAction;

	// Header widgets:
	QLabel* m_transferBadge = nullptr;
	QLabel*          m_stagePrefixLabel = nullptr;
	QComboBox*       m_stageNameCombo = nullptr;
	ElidedLabel* m_overridesTag = nullptr;
	TimestepSpinBox* m_targetSpin = nullptr;           // stores millions; multiply by 1e6 for uint64
	QLabel*          m_currentTimestepsLabel = nullptr;
	QLabel*          m_etaLabel = nullptr;
	QLabel*          m_versionLabel = nullptr;
	QWidget* m_transferInfoRow = nullptr;
	QLabel* m_transferHintLabel = nullptr;
	QLabel* m_teacherSummaryLabel = nullptr;
	QString m_teacherSummaryText;
	QToolButton*     m_expandButton = nullptr;
	QPushButton*     m_upButton = nullptr;
	QPushButton*     m_downButton = nullptr;
	QPushButton*     m_deleteButton = nullptr;

	// Body widgets:
	QGroupBox*    m_bodyBox = nullptr;
	QCheckBox*    m_startsNewChainCheck = nullptr;
	QGroupBox*    m_bootstrapGroup = nullptr;
	QRadioButton* m_bootstrapNewRadio = nullptr;
	QRadioButton* m_bootstrapLatestRadio = nullptr;
	QRadioButton* m_bootstrapContinueRadio = nullptr;
	QRadioButton* m_bootstrapLoadRadio = nullptr;
	QLabel*       m_latestSegmentLabel = nullptr;
	QComboBox*    m_existingVersionCombo = nullptr;
	QComboBox*    m_sourceStageCombo = nullptr;
	QComboBox*    m_sourceVersionCombo = nullptr;
	QLabel*       m_sourceStageLabel = nullptr;
	QLabel*       m_sourceVersionLabel = nullptr;
	QWidget*      m_branchOptionsWidget = nullptr;
	QRadioButton* m_branchContinueRadio = nullptr;
	QRadioButton* m_branchSelectedRadio = nullptr;
	QComboBox*    m_branchSelectedCombo = nullptr;
	QRadioButton* m_branchCreateRadio = nullptr;
	QLineEdit*    m_newBranchEdit = nullptr;
	QLabel*       m_subsequentInfoLabel = nullptr;
	QGroupBox*    m_versionGroup = nullptr;

	QRadioButton* m_versionNoneRadio = nullptr;
	QRadioButton* m_versionMinorRadio = nullptr;
	QRadioButton* m_versionMajorRadio = nullptr;
	QCheckBox*    m_overrideVersionCheck = nullptr;
	QSpinBox*     m_overrideMajorSpin = nullptr;
	QSpinBox*     m_overrideMinorSpin = nullptr;
	QTextEdit*    m_versionNotesEdit = nullptr;

	TrainOnGroup* m_trainOnGroup = nullptr;
	QGroupBox* m_teacherGroup = nullptr;
	QWidget* m_teacherForm = nullptr;
	QComboBox* m_teacherAgent = nullptr;
	QComboBox* m_teacherBuild = nullptr;
	QComboBox* m_teacherSegment = nullptr;
	std::optional<RocketForgeTraining::TransferSettings> m_transferSettings;

	QGroupBox* m_warmStartGroup = nullptr;
	QGroupBox* m_runOptionsGroup = nullptr;
	QCheckBox*    m_warmStartCheck = nullptr;
	QSpinBox*     m_warmStartIterSpin = nullptr;
	QCheckBox*    m_keepRunIdCheck = nullptr;
	QCheckBox*    m_staticOpponentsCheck = nullptr;

	QTimer*       m_notesDebounceTimer = nullptr;
	QString       m_createdSegmentId;
	std::optional<RocketForgeTraining::RequestedStageSetup> m_requestedSetup;

	/** Set when a live run finishes this row; replaced by the planned label on the next plan. */
	QString       m_completionPreviewText;
	QString       m_latestSegmentId;
	QString       m_latestSegmentBranchName = "main";
	QString       m_continueBranchName = "main";
	bool          m_emittingChange = false;
	bool          m_active = false;
	bool m_invalid = false;

	/** True once the user has ticked or unticked Static Opponents, or a saved entry carries a value for it. */
	bool          m_staticOpponentsSetByHand = false;
	bool          m_resolvingStaticOpponents = false;

	/** True once the user has changed the warm start, or a saved entry carries a value for it. */
	bool m_warmStartCheckSetByHand = false;
	bool m_warmStartIterationsSetByHand = false;
	bool m_showingWarmStart = false;
};
