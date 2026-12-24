#include "TrainingQueueWidget.h"
#include "TrainingStageRowWidget.h"
#include "ThemeUtils.h"
#include "TransferTargetHint.h"

#include <StageQueue/StageQueueRunner.h>
#include <TrainingSetup/VersionManagement.h>

#include <QDebug>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStringList>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <exception>
#include <optional>

using namespace RocketForgeTraining;

namespace
{
	constexpr int VERSION_LABEL_DELAY_MS = 300;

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
	m_emptyLabel = new QLabel("No segments queued. Click '+ Add Training Segment' or '+ Add Transfer Segment' to begin.", this);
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
	m_addTransferButton = new QPushButton("+ Add Transfer Segment", this);
	m_addTransferButton->setObjectName("addTransferSegmentButton");
	m_resetProgressButton = new QPushButton("Reset Progress", this);
	m_resetProgressButton->setObjectName("resetProgressButton");
	m_resetProgressButton->setToolTip("Forget the segments this queue recorded so the next run starts it over. Trained segments stay in the build.");

	auto* buttonRow = new QHBoxLayout();
	buttonRow->addWidget(m_addButton);
	buttonRow->addWidget(m_addTransferButton);
	buttonRow->addWidget(m_resetProgressButton);
	buttonRow->addStretch();
	rootLayout->addLayout(buttonRow);

	connect(m_addButton, &QPushButton::clicked, this, &TrainingQueueWidget::OnAddStageClicked);
	connect(m_addTransferButton, &QPushButton::clicked, this, &TrainingQueueWidget::OnAddTransferClicked);
	connect(m_resetProgressButton, &QPushButton::clicked, this, &TrainingQueueWidget::resetProgressRequested);

	rootLayout->addStretch();

	m_versionLabelTimer = new QTimer(this);
	m_versionLabelTimer->setSingleShot(true);
	m_versionLabelTimer->setInterval(VERSION_LABEL_DELAY_MS);
	connect(m_versionLabelTimer, &QTimer::timeout, this, &TrainingQueueWidget::RefreshAllVersionLabels);

	RebuildEmptyState();
	UpdateResetProgressButton();
	UpdateAddTransferButton();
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
	m_rowsRearranged = false;

	// Populate from provided stages
	for (const auto& stage : stages) {
		InsertRow(static_cast<int>(m_rows.size()), stage);
	}

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	UpdateResetProgressButton();
	UpdateAddTransferButton();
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

	// A run is about to fill in the labels itself, so a planned refresh must not come after it.
	if (readOnly && m_versionLabelTimer->isActive())
		RefreshAllVersionLabels();

	for (auto* row : m_rows)
		row->SetReadOnly(readOnly);
	m_addButton->setEnabled(!readOnly);
	UpdateResetProgressButton();
	UpdateAddTransferButton();
}

bool TrainingQueueWidget::IsReadOnly() const
{
	return m_readOnly;
}

void TrainingQueueWidget::ClearCreatedIds()
{
	for (auto* row : m_rows)
		row->ClearCreatedIds();
	RefreshAllVersionLabels();
	UpdateResetProgressButton();
	UpdateAddTransferButton();
}

void TrainingQueueWidget::FlushPendingNotes() {
	for (TrainingStageRowWidget* row : m_rows)
		row->FlushPendingNotes();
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

// ─────────────────────────────────────────────
// Private slots
// ─────────────────────────────────────────────

void TrainingQueueWidget::OnAddStageClicked()
{
	// Determine default target: previous row's target + 100M, or 100M if first
	quint64 defaultTarget = 100'000'000ULL;
	for (auto row = m_rows.crbegin(); row != m_rows.crend(); ++row) {
		const StageSettings prev = (*row)->ToStageSettings();
		if (prev.targetTotalTimesteps || prev.startsNewChain) {
			defaultTarget += prev.targetTotalTimesteps;
			break;
		}
	}

	StageSettings defaults;
	defaults.targetTotalTimesteps = defaultTarget;

	InsertRow(static_cast<int>(m_rows.size()), defaults);
	m_rowsRearranged = true;

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	emit changed();
}

void TrainingQueueWidget::OnAddTransferClicked() {
	StageSettings defaults;
	defaults.targetTotalTimesteps = ForgeGUI::DefaultTransferTarget();
	defaults.transfer = TransferSettings{};
	defaults.transfer->teacherAgent = m_agentName.toStdString();
	if (!m_rows.isEmpty())
		defaults.stageName = m_rows.first()->ToStageSettings().stageName;

	InsertRow(0, defaults);
	m_rowsRearranged = true;

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	UpdateAddTransferButton();
	emit changed();
}

void TrainingQueueWidget::OnRowChanged()
{
	RefreshValidationStyles();
	UpdateDefaultBranchNames();
	m_versionLabelTimer->start();
	UpdateResetProgressButton();
	UpdateAddTransferButton();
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
	m_rowsRearranged = true;
	m_rowsLayout->removeWidget(row);
	row->deleteLater();

	RenumberRows();
	RebuildEmptyState();
	RefreshValidationStyles();
	UpdateResetProgressButton();
	UpdateAddTransferButton();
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

	// The transfer row stays in slot 1.
	if (m_rows[idx - 1]->IsTransfer())
		return;

	int newIdx = idx - 1;
	m_rows.swapItemsAt(idx, newIdx);
	m_rowsRearranged = true;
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
	if (idx < 0 || idx >= m_rows.size() - 1 || row->IsTransfer())
		return;

	int newIdx = idx + 1;
	m_rows.swapItemsAt(idx, newIdx);
	m_rowsRearranged = true;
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

void TrainingQueueWidget::UpdateDefaultBranchNames() {
	QString previousBranchName = "main";

	for (int i = 0; i < m_rows.size(); ++i) {
		const bool chainStart = i == 0 || m_rows[i]->ToStageSettings().startsNewChain;
		m_rows[i]->SetDefaultBranchName(chainStart ? QString("main") : previousBranchName);
		previousBranchName = NormalizeBranchName(QString::fromStdString(m_rows[i]->ToStageSettings().branchName));
	}
}

void TrainingQueueWidget::RefreshAllVersionLabels()
{
	m_versionLabelTimer->stop();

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
	UpdateDefaultBranchNames();

	for (TrainingStageRowWidget* row : m_rows) {
		row->SetAvailableBranchNames(knownBranches);
		AddUniqueBranchName(knownBranches, NormalizeBranchName(QString::fromStdString(row->ToStageSettings().branchName)));
	}

	const std::vector<QueuePlanEntry> plan = PlanStages(m_agentName, m_buildName, Stages());
	for (int i = 0; i < m_rows.size(); ++i) {
		const size_t planIndex = static_cast<size_t>(i);
		m_rows[i]->SetPlannedAction(planIndex < plan.size() ? std::optional<QueuePlanEntry>(plan[planIndex]) : std::nullopt);
	}
}

bool TrainingQueueWidget::HasRecordedProgress() const {
	return std::any_of(m_rows.begin(), m_rows.end(), [](const TrainingStageRowWidget* row) {
		return !row->ToStageSettings().createdSegmentId.empty();
	});
}

void TrainingQueueWidget::UpdateResetProgressButton() {
	m_resetProgressButton->setEnabled(!m_readOnly && HasRecordedProgress());
}

void TrainingQueueWidget::UpdateAddTransferButton() {
	const bool hasTransfer = !m_rows.isEmpty() && m_rows.first()->IsTransfer();
	const bool recorded = HasRecordedProgress();

	m_addTransferButton->setVisible(!hasTransfer);
	m_addTransferButton->setEnabled(!m_readOnly && !recorded);
	m_addTransferButton->setToolTip(recorded ? "Reset progress before adding a transfer segment." : "");
}

TrainingStageRowWidget* TrainingQueueWidget::InsertRow(int index, const StageSettings& stage) {
	auto* row = new TrainingStageRowWidget(this);
	row->SetAgentName(m_agentName);
	row->SetBuildName(m_buildName);
	row->FromStageSettings(stage);
	row->SetReadOnly(m_readOnly);

	connect(row, &TrainingStageRowWidget::changed, this, &TrainingQueueWidget::OnRowChanged);
	connect(row, &TrainingStageRowWidget::deleteRequested, this, &TrainingQueueWidget::OnRowDelete);
	connect(row, &TrainingStageRowWidget::moveUpRequested, this, &TrainingQueueWidget::OnRowMoveUp);
	connect(row, &TrainingStageRowWidget::moveDownRequested, this, &TrainingQueueWidget::OnRowMoveDown);

	m_rows.insert(index, row);
	m_rowsLayout->insertWidget(index, row);
	return row;
}

void TrainingQueueWidget::RefreshValidationStyles()
{
	quint64 prevTarget = 0;
	for (int i = 0; i < m_rows.size(); ++i) {
		const StageSettings s = m_rows[i]->ToStageSettings();
		const QString name    = QString::fromStdString(s.stageName);

		bool isInvalid = false;

		if (name.trimmed().isEmpty() || !m_rows[i]->HasKnownStage() || s.EffectiveTarget() == 0)
			isInvalid = true;

		// A chain start begins its own count, so its target need not exceed the previous entry's.
		if (!isInvalid && i > 0 && !s.startsNewChain && s.EffectiveTarget() <= prevTarget)
			isInvalid = true;

		m_rows[i]->SetInvalid(isInvalid);

		if (s.targetTotalTimesteps || s.startsNewChain)
			prevTarget = s.targetTotalTimesteps;
	}
}
