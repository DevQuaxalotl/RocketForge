#pragma once

#include <QWidget>
#include <QVector>

#include "Settings/ForgeSettings.h"

class TrainingStageRowWidget;
class QPushButton;
class QTimer;
class QVBoxLayout;
class QLabel;

class TrainingQueueWidget : public QWidget
{
	Q_OBJECT
public:
	explicit TrainingQueueWidget(QWidget* parent = nullptr);

	void SetAgentName(const QString& agentName);
	void SetBuildName(const QString& buildName);

	QString BuildName() const { return m_buildName; }

	void SetStages(const std::vector<RocketForgeTraining::StageSettings>& stages);
	std::vector<RocketForgeTraining::StageSettings> Stages() const;
	void ClearCreatedIds();

	/** Emits changed() now for notes that are still waiting for typing to pause. */
	void FlushPendingNotes();

	/** True once rows were added, deleted or moved since SetStages or ClearRowsRearranged, so row numbers no longer match the file's. */
	bool RowsRearranged() const { return m_rowsRearranged; }

	void ClearRowsRearranged() { m_rowsRearranged = false; }

	void SetReadOnly(bool readOnly);
	bool IsReadOnly() const;
	void UpdateLiveTotalTimesteps(int stageIndex, quint64 totalTimesteps);
	void UpdateLiveEta(int stageIndex, const QString& etaText);
	void MarkStageCompleted(int stageIndex, const QString& versionId);
	void SetActiveStage(int stageIndex);
	void RefreshColorMode();

signals:
	void changed();

	/** The user asked to reset the queue's recorded progress; the owner confirms, resets, and saves. */
	void resetProgressRequested();

private slots:
	void OnAddStageClicked();

	/** Inserts the queue's one transfer row in slot 1; the button is hidden while that row exists. */
	void OnAddTransferClicked();

	void OnRowChanged();
	void OnRowDelete();
	void OnRowMoveUp();
	void OnRowMoveDown();

private:
	friend class TrainingDashboardTests;

	void RebuildEmptyState();
	void RenumberRows();
	void RefreshValidationStyles();
	void RefreshAllVersionLabels();

	/** Gives each row the branch it follows when it names none itself. Reads nothing from disk. */
	void UpdateDefaultBranchNames();

	/** True when any row records a segment it created, which only Reset Progress clears. */
	bool HasRecordedProgress() const;

	void UpdateResetProgressButton();
	void UpdateAddTransferButton();

	/** Builds a row for `stage`, wires its signals, and inserts it at `index`; the caller refreshes the queue afterwards. */
	TrainingStageRowWidget* InsertRow(int index, const RocketForgeTraining::StageSettings& stage);

	QString                              m_agentName;
	QString                              m_buildName;
	QVBoxLayout*                         m_rowsLayout = nullptr;
	QVector<TrainingStageRowWidget*>     m_rows;
	QPushButton*                         m_addButton = nullptr;
	QPushButton* m_addTransferButton = nullptr;
	QPushButton*                         m_resetProgressButton = nullptr;
	QLabel*                              m_emptyLabel = nullptr;

	/** Runs RefreshAllVersionLabels once edits pause, because it reads the build's segments from disk. */
	QTimer* m_versionLabelTimer = nullptr;

	bool                                 m_readOnly = false;
	bool m_rowsRearranged = false;
};
