#include "TrainingQueueWidget.h"
#include "TrainingStageRowWidget.h"
#include "ThemeUtils.h"

#include <StageQueue/StageQueueRunner.h>
#include <TrainingSetup/VersionManagement.h>

#include <QDebug>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>
#include <exception>
#include <optional>

using namespace RocketForgeTraining;

namespace
{
	constexpr const char* InvalidRowStyle = "QWidget { border: 1px solid #ff7d7d; }";

	QString NormalizeBranchName(const QString& branchName)
	{
		const QString trimmed = branchName.trimmed();
		return trimmed.isEmpty() ? QString("main") : trimmed;
	}

	void AddUniqueBranchName(QStringList& branchNames, const QString& branchName)
	{
		const QString normalized = NormalizeBranchName(branchName);
		if (!branchNames.contains(normalized, Qt::CaseSensitive))
			branchNames.append(normalized);
	}

	/** Empty when there is no agent or build to plan against, or when planning fails. */
	std::vector<QueuePlanEntry> PlanStages(const QString& agentName, const QString& buildName, const std::vector<StageSettings>& stages)
	{
		if (agentName.trimmed().isEmpty() || buildName.trimmed().isEmpty())
			return {};

		ForgeSettings settings;
		settings.agentName = agentName.toStdString();
		settings.buildName = buildName.toStdString();
		settings.stages = stages;

		try {
			return PlanQueue(settings);
		} catch (const std::exception& error) {
			qWarning() << "Could not plan the training queue:" << error.what();
			return {};
		}
	}
}

// ─────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────

TrainingQueueWidget::TrainingQueueWidget(QWidget* parent)
	: QWidget(parent)
{
	setObjectName("trainingQueueWidget");

	auto* rootLayout = new QVBoxLayout(this);
	rootLayout->setContentsMargins(4, 4, 4, 4);
	rootLayout->setSpacing(4);

	// Empty state label
	m_emptyLabel = new QLabel("No segments queued. Click '+ Add Training Segment' to begin.", this);
	m_emptyLabel->setAlignment(Qt::AlignCenter);
	m_emptyLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");
	m_emptyLabel->setStyleSheet("font-style: italic;");
	rootLayout->addWidget(m_emptyLabel);

	// Stage rows layout
	m_rowsLayout = new QVBoxLayout();
	m_rowsLayout->setContentsMargins(0, 0, 0, 0);
	m_rowsLayout->setSpacing(2);
	rootLayout->addLayout(m_rowsLayout);

	m_addButton = new QPushButton("+ Add Training Segment", this);
	m_resetProgressButton = new QPushButton("Reset Progress", this);
	m_resetProgressButton->setObjectName("resetProgressButton");
	m_resetProgressButton->setToolTip("Forget the segments this queue recorded so the next run starts it over. Trained segments stay in the build.");

	auto* buttonRow = new QHBoxLayout();
	buttonRow->addWidget(m_addButton);
	buttonRow->addWidget(m_resetProgressButton);
	buttonRow->addStretch();
	rootLayout->addLayout(buttonRow);

	connect(m_addButton, &QPushButton::clicked, this, &TrainingQueueWidget::OnAddStageClicked);
	connect(m_resetProgressButton, &QPushButton::clicked, this, &TrainingQueueWidget::resetProgressRequested);

	rootLayout->addStretch();

	RebuildEmptyState();
	UpdateResetProgressButton();
}

// ─────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────

void TrainingQueueWidget::SetAgentName(const QString& agentName)
{
	m_agentName = agentName;
	for (auto* row : m_rows)
		row->SetAgentName(agentName);
}

void TrainingQueueWidget::SetBuildName(const QString& buildName)
{
	m_buildName = buildName.trimmed();
	for (auto* row : m_rows)
		row->SetBuildName(m_buildName);
	RefreshAllVersionLabels();
}

void TrainingQueueWidget::SetStages(const std::vector<StageSettings>& stages)
{
	// Clear existing rows
	for (auto* row : m_rows) {
		m_rowsLayout->removeWidget(row);
		row->deleteLater();
	}
	m_rows.clear();

	// Populate from provided stages
	for (const auto& stage : stages) {
		auto* row = new TrainingStageRowWidget(this);
		row->SetAgentName(m_agentName);
		row->SetBuildName(m_buildName);
		row->FromStageSettings(stage);
		row->SetReadOnly(m_readOnly);

		connect(row, &TrainingStageRowWidget::changed,          this, &TrainingQueueWidget::OnRowChanged);
		connect(row, &TrainingStageRowWidget::deleteRequested,  this, &TrainingQueueWidget::OnRowDelete);
		connect(row, &TrainingStageRowWidget::moveUpRequested,  this, &TrainingQueueWidget::OnRowMoveUp);
		connect(row, &TrainingStageRowWidget::moveDownRequested,this, &TrainingQueueWidget::OnRowMoveDown);

		m_rows.append(row);
		m_rowsLayout->addWidget(row);
	}

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	UpdateResetProgressButton();
	// No changed() emit — this is a load, not a user action
}

std::vector<StageSettings> TrainingQueueWidget::Stages() const
{
	std::vector<StageSettings> result;
	result.reserve(static_cast<size_t>(m_rows.size()));
	for (const auto* row : m_rows)
		result.push_back(row->ToStageSettings());
	return result;
}

void TrainingQueueWidget::SetReadOnly(bool readOnly)
{
	m_readOnly = readOnly;
	for (auto* row : m_rows)
		row->SetReadOnly(readOnly);
	m_addButton->setEnabled(!readOnly);
	UpdateResetProgressButton();
}

bool TrainingQueueWidget::IsReadOnly() const
{
	return m_readOnly;
}

void TrainingQueueWidget::SetValidationStylesSuppressed(bool suppressed)
{
	if (m_validationStylesSuppressed == suppressed)
		return;

	m_validationStylesSuppressed = suppressed;
	RefreshValidationStyles();
}

void TrainingQueueWidget::ClearCreatedIds()
{
	for (auto* row : m_rows)
		row->ClearCreatedIds();
	RefreshAllVersionLabels();
	UpdateResetProgressButton();
}

void TrainingQueueWidget::UpdateLiveTotalTimesteps(int stageIndex, quint64 totalTimesteps)
{
	if (stageIndex < 0 || stageIndex >= m_rows.size())
		return;
	m_rows[stageIndex]->UpdateLiveTotalTimesteps(totalTimesteps);
}

void TrainingQueueWidget::UpdateLiveEta(int stageIndex, const QString& etaText)
{
	if (stageIndex < 0 || stageIndex >= m_rows.size())
		return;
	m_rows[stageIndex]->UpdateEtaText(etaText);
}

void TrainingQueueWidget::MarkStageCompleted(int stageIndex, const QString& versionId)
{
	if (stageIndex < 0 || stageIndex >= m_rows.size())
		return;
	m_rows[stageIndex]->MarkCompleted(versionId);
}

void TrainingQueueWidget::SetActiveStage(int stageIndex)
{
	for (int i = 0; i < m_rows.size(); ++i)
		m_rows[i]->SetActive(i == stageIndex);
}

void TrainingQueueWidget::RefreshColorMode()
{
	for (TrainingStageRowWidget* row : m_rows)
		row->RefreshColorMode();
}

QStringList TrainingQueueWidget::ValidationErrors() const
{
	QStringList errors;

	quint64 prevTarget = 0;
	for (int i = 0; i < m_rows.size(); ++i) {
		const StageSettings s = m_rows[i]->ToStageSettings();
		const QString name    = QString::fromStdString(s.stageName);
		const int     segmentN  = i + 1;

		// Empty name
		if (name.trimmed().isEmpty())
			errors.append(QString("Segment %1: empty training stage name.").arg(segmentN));

		if ((s.bootstrap.branchMode == BootstrapConfig::BranchMode::CreateNew ||
			 s.bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueSelected) &&
			QString::fromStdString(s.branchName).trimmed().isEmpty()) {
			errors.append(QString("Segment %1: branch name is required.").arg(segmentN));
		}

		// A chain start begins its own count, so its target need not exceed the previous entry's.
		if (i > 0 && !s.startsNewChain && s.targetTotalTimesteps <= prevTarget)
			errors.append(QString("Segment %1: target must be greater than previous segment.").arg(segmentN));

		prevTarget = s.targetTotalTimesteps;
	}

	return errors;
}

// ─────────────────────────────────────────────
// Private slots
// ─────────────────────────────────────────────

void TrainingQueueWidget::OnAddStageClicked()
{
	// Determine default target: previous row's target + 100M, or 100M if first
	quint64 defaultTarget = 100'000'000ULL;
	if (!m_rows.isEmpty()) {
		const StageSettings prev = m_rows.last()->ToStageSettings();
		defaultTarget = prev.targetTotalTimesteps + 100'000'000ULL;
	}

	StageSettings defaults;
	defaults.targetTotalTimesteps = defaultTarget;

	auto* row = new TrainingStageRowWidget(this);
	row->SetAgentName(m_agentName);
	row->SetBuildName(m_buildName);
	row->FromStageSettings(defaults);

	connect(row, &TrainingStageRowWidget::changed,          this, &TrainingQueueWidget::OnRowChanged);
	connect(row, &TrainingStageRowWidget::deleteRequested,  this, &TrainingQueueWidget::OnRowDelete);
	connect(row, &TrainingStageRowWidget::moveUpRequested,  this, &TrainingQueueWidget::OnRowMoveUp);
	connect(row, &TrainingStageRowWidget::moveDownRequested,this, &TrainingQueueWidget::OnRowMoveDown);

	m_rows.append(row);
	m_rowsLayout->addWidget(row);

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	emit changed();
}

void TrainingQueueWidget::OnRowChanged()
{
	RefreshValidationStyles();
	RefreshAllVersionLabels();
	UpdateResetProgressButton();
	emit changed();
}

void TrainingQueueWidget::OnRowDelete()
{
	auto* row = qobject_cast<TrainingStageRowWidget*>(sender());
	if (!row)
		return;

	int idx = m_rows.indexOf(row);
	if (idx < 0)
		return;

	m_rows.removeAt(idx);
	m_rowsLayout->removeWidget(row);
	row->deleteLater();

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	UpdateResetProgressButton();
	emit changed();
}

void TrainingQueueWidget::OnRowMoveUp()
{
	auto* row = qobject_cast<TrainingStageRowWidget*>(sender());
	if (!row)
		return;

	int idx = m_rows.indexOf(row);
	if (idx <= 0)
		return;

	int newIdx = idx - 1;
	m_rows.swapItemsAt(idx, newIdx);
	m_rowsLayout->removeWidget(row);
	m_rowsLayout->insertWidget(newIdx, row);

	RenumberRows();
	RefreshValidationStyles();
	emit changed();
}

void TrainingQueueWidget::OnRowMoveDown()
{
	auto* row = qobject_cast<TrainingStageRowWidget*>(sender());
	if (!row)
		return;

	int idx = m_rows.indexOf(row);
	if (idx < 0 || idx >= m_rows.size() - 1)
		return;

	int newIdx = idx + 1;
	m_rows.swapItemsAt(idx, newIdx);
	m_rowsLayout->removeWidget(row);
	m_rowsLayout->insertWidget(newIdx, row);

	RenumberRows();
	RefreshValidationStyles();
	emit changed();
}

// ─────────────────────────────────────────────
// Private helpers
// ─────────────────────────────────────────────

void TrainingQueueWidget::RebuildEmptyState()
{
	m_emptyLabel->setVisible(m_rows.isEmpty());
}

void TrainingQueueWidget::RenumberRows()
{
	const bool showPrefix = !m_rows.isEmpty();
	for (int i = 0; i < m_rows.size(); ++i) {
		m_rows[i]->SetIsFirstStage(i == 0);
		m_rows[i]->SetStageNumber(i + 1);
		m_rows[i]->SetStageNumberPrefixVisible(showPrefix);
	}
	RefreshAllVersionLabels();
}

void TrainingQueueWidget::RefreshAllVersionLabels()
{
	if (m_rows.isEmpty())
		return;

	QStringList knownBranches;
	AddUniqueBranchName(knownBranches, "main");
	if (!m_agentName.trimmed().isEmpty() && !m_buildName.trimmed().isEmpty()) {
		for (const std::string& branchName : RocketForgeTraining::ListBuildBranches(
				 m_agentName.toStdString(),
				 m_buildName.toStdString(),
				 true)) {
			AddUniqueBranchName(knownBranches, QString::fromStdString(branchName));
		}
	}

	// Each row's branch name depends on its default, so the defaults are settled before the queue is planned.
	QString previousBranchName = "main";
	for (int i = 0; i < m_rows.size(); ++i) {
		const bool chainStart = i == 0 || m_rows[i]->ToStageSettings().startsNewChain;
		m_rows[i]->SetDefaultBranchName(chainStart ? QString("main") : previousBranchName);
		m_rows[i]->SetAvailableBranchNames(knownBranches);

		const QString rowBranchName = NormalizeBranchName(QString::fromStdString(m_rows[i]->ToStageSettings().branchName));
		AddUniqueBranchName(knownBranches, rowBranchName);
		previousBranchName = rowBranchName;
	}

	const std::vector<QueuePlanEntry> plan = PlanStages(m_agentName, m_buildName, Stages());
	for (int i = 0; i < m_rows.size(); ++i) {
		const size_t planIndex = static_cast<size_t>(i);
		m_rows[i]->SetPlannedAction(planIndex < plan.size() ? std::optional<QueuePlanEntry>(plan[planIndex]) : std::nullopt);
	}
}

void TrainingQueueWidget::UpdateResetProgressButton()
{
	const std::vector<StageSettings> stages = Stages();
	const bool anyRecorded = std::any_of(stages.begin(), stages.end(), [](const StageSettings& stage) {
		return !stage.createdSegmentId.empty();
	});

	m_resetProgressButton->setEnabled(!m_readOnly && anyRecorded);
}

void TrainingQueueWidget::RefreshValidationStyles()
{
	if (m_validationStylesSuppressed) {
		for (auto* row : m_rows) {
			if (row->styleSheet() == InvalidRowStyle)
				row->setStyleSheet("");
		}
		return;
	}

	quint64 prevTarget = 0;
	for (int i = 0; i < m_rows.size(); ++i) {
		const StageSettings s = m_rows[i]->ToStageSettings();
		const QString name    = QString::fromStdString(s.stageName);

		bool isInvalid = false;

		// Empty name
		if (name.trimmed().isEmpty())
			isInvalid = true;

		// A chain start begins its own count, so its target need not exceed the previous entry's.
		if (!isInvalid && i > 0 && !s.startsNewChain && s.targetTotalTimesteps <= prevTarget)
			isInvalid = true;

		if (isInvalid)
			m_rows[i]->setStyleSheet(InvalidRowStyle);
		else
			m_rows[i]->setStyleSheet("");

		prevTarget = s.targetTotalTimesteps;
	}
}
