#include "RLBotModeRoutingWidget.h"

#include "ThemeUtils.h"

#include <RocketForgeInference/Agents/RLBotModelRouting.h>

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QStandardPaths>
#include <QTableWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

using RocketForge::FormatGameModeName;
using RocketForge::GAME_MODE_NAMES;
using RocketForge::RLBotTeamSizePattern;
using RocketForgeTraining::ExportSegmentRef;
using RocketForgeTraining::LocalMultiModeRLBotExportInfo;
using RocketForgeTraining::MultiModeExportRoute;
using RocketForgeTraining::MultiModeExportSpec;
using RocketForgeTraining::SubmittalBotMetadata;

namespace {

	enum RouteColumn {
		GameModeCol = 0,
		TeamSizesCol = 1,
		SegmentCol = 2,
		RemoveCol = 3,
		RouteColumnCount = 4,
	};

	constexpr int ANY_MODE_DATA_VALUE = -1;
	constexpr int ROUTE_ROW_HEIGHT = 32;
	constexpr int ROUTES_TABLE_MIN_HEIGHT = 148;
	constexpr int GAME_MODE_COLUMN_WIDTH = 126;
	constexpr int TEAM_SIZES_COLUMN_WIDTH = 110;
	constexpr int REMOVE_COLUMN_WIDTH = 84;
	constexpr int MULTI_MODE_DIALOG_WIDTH = 860;
	constexpr int MULTI_MODE_DIALOG_HEIGHT = 480;
	constexpr int SUBMITTAL_SINGLE_WIDTH = 640;
	constexpr int SUBMITTAL_SINGLE_HEIGHT = 560;
	constexpr int SUBMITTAL_MULTI_WIDTH = 860;
	constexpr int SUBMITTAL_MULTI_HEIGHT = 840;
	constexpr int DESCRIPTION_FIELD_HEIGHT = 58;

	QString JoinSubmittalTags(const std::vector<std::string>& tags) {
		QStringList joined;

		for (const std::string& tag : tags)
			joined << QString::fromStdString(tag);

		return joined.join(", ");
	}

	std::vector<std::string> ParseSubmittalTags(const QString& text) {
		std::vector<std::string> tags;

		for (const QString& raw : text.split(',', Qt::SkipEmptyParts)) {
			const QString trimmed = raw.trimmed();

			if (!trimmed.isEmpty())
				tags.push_back(trimmed.toStdString());
		}

		return tags;
	}

	QString SuggestTeamSizeForSegment(const ExportSegmentChoice& choice) {
		if (choice.maxTeamSize == 1)
			return "1v1";
		if (choice.maxTeamSize == 2)
			return "2v2";
		if (choice.maxTeamSize == 3)
			return "3v3";

		return QString("%1v%1").arg(std::max(1, choice.maxTeamSize));
	}

	QStringList CommonTeamSizePresets() {
		return {
			"1v1",
			"2v2",
			"3v3",
			"1v2",
			"1v3",
			"2v3",
			"1vX",
			"2vX",
			"Xv1",
			"Any",
		};
	}

	QString FormatSegmentRef(const ExportSegmentRef& ref) {
		return QString("%1/%2").arg(
			QString::fromStdString(ref.buildName),
			QString::fromStdString(ref.versionId)
		);
	}

}

RLBotModeRoutingWidget::RLBotModeRoutingWidget(
	const std::vector<ExportSegmentChoice>& availableSegments,
	const std::vector<ExportSegmentRef>& initialSelected,
	QWidget* parent
)
		: QWidget(parent)
		, m_availableSegments(availableSegments) {
	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);
	layout->setSpacing(8);

	auto* defaultRow = new QHBoxLayout;
	auto* defaultLabel = new QLabel("Fallback Model:", this);
	m_defaultSegmentCombo = CreateSegmentCombo({});
	m_defaultSegmentCombo->setToolTip(
		"Used whenever a live match does not match any specific mode route below."
	);

	defaultRow->addWidget(defaultLabel);
	defaultRow->addWidget(m_defaultSegmentCombo, 1);
	layout->addLayout(defaultRow);

	m_missingSegmentsLabel = new QLabel(this);
	m_missingSegmentsLabel->setWordWrap(true);
	m_missingSegmentsLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");
	m_missingSegmentsLabel->setVisible(false);
	layout->addWidget(m_missingSegmentsLabel);

	m_routesTable = new QTableWidget(0, RouteColumnCount, this);
	m_routesTable->setHorizontalHeaderLabels({ "Game Mode", "Team Sizes", "Segment", "" });
	m_routesTable->verticalHeader()->setVisible(false);
	m_routesTable->verticalHeader()->setDefaultSectionSize(ROUTE_ROW_HEIGHT);
	m_routesTable->setSelectionMode(QAbstractItemView::NoSelection);
	m_routesTable->setFocusPolicy(Qt::NoFocus);
	m_routesTable->setMinimumHeight(ROUTES_TABLE_MIN_HEIGHT);

	QHeaderView* header = m_routesTable->horizontalHeader();
	header->setSectionResizeMode(GameModeCol, QHeaderView::Fixed);
	header->setSectionResizeMode(TeamSizesCol, QHeaderView::Fixed);
	header->setSectionResizeMode(SegmentCol, QHeaderView::Stretch);
	header->setSectionResizeMode(RemoveCol, QHeaderView::Fixed);
	header->resizeSection(GameModeCol, GAME_MODE_COLUMN_WIDTH);
	header->resizeSection(TeamSizesCol, TEAM_SIZES_COLUMN_WIDTH);
	header->resizeSection(RemoveCol, REMOVE_COLUMN_WIDTH);
	layout->addWidget(m_routesTable, 1);

	auto* footerRow = new QHBoxLayout;
	m_addRouteButton = new QPushButton("+ Add Mode Route", this);
	auto* hintLabel = new QLabel(
		"Team sizes are own vs opponent (e.g. 1v3 = you are solo vs 3, 1vX = solo vs any). "
		"Switches live if players join or leave.",
		this
	);
	hintLabel->setWordWrap(true);
	hintLabel->setProperty(ForgeGUI::TextRoleProperty, "muted");

	footerRow->addWidget(m_addRouteButton);
	footerRow->addWidget(hintLabel, 1);
	layout->addLayout(footerRow);

	connect(m_addRouteButton, &QPushButton::clicked, this, [this]() {
		ExportSegmentRef fallbackRef = {};
		const int idx = m_defaultSegmentCombo->currentIndex();

		if (idx >= 0 && idx < static_cast<int>(m_availableSegments.size())) {
			fallbackRef.buildName = m_availableSegments[idx].buildName;
			fallbackRef.versionId = m_availableSegments[idx].versionId;
		}

		// Pick the next common symmetric mode that is not already in the table.
		QString nextPattern = "2v2";
		std::set<QString> existing;

		for (int row = 0; row < m_routesTable->rowCount(); ++row) {
			if (auto* combo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, TeamSizesCol)))
				existing.insert(combo->currentText().trimmed().toLower());
		}

		for (const QString& candidate : { QString("1v1"), QString("2v2"), QString("3v3"), QString("1vX") }) {
			if (!existing.contains(candidate.toLower())) {
				nextPattern = candidate;
				break;
			}
		}

		AddRouteRow(RocketSim::GameMode::SOCCAR, nextPattern, fallbackRef);
	});

	PopulateInitialRoutes(initialSelected);
}

int RLBotModeRoutingWidget::FindSegmentIndex(const ExportSegmentRef& ref) const {
	for (size_t i = 0; i < m_availableSegments.size(); ++i) {
		if (m_availableSegments[i].buildName == ref.buildName && m_availableSegments[i].versionId == ref.versionId)
			return static_cast<int>(i);
	}

	return -1;
}

QComboBox* RLBotModeRoutingWidget::CreateSegmentCombo(const ExportSegmentRef& selected) const {
	auto* combo = new QComboBox;

	for (const ExportSegmentChoice& choice : m_availableSegments)
		combo->addItem(QString::fromStdString(choice.displayLabel));

	const int idx = FindSegmentIndex(selected);
	if (idx >= 0)
		combo->setCurrentIndex(idx);
	else if (combo->count() > 0)
		combo->setCurrentIndex(0);

	return combo;
}

QComboBox* RLBotModeRoutingWidget::CreateGameModeCombo(std::optional<RocketSim::GameMode> selected) const {
	auto* combo = new QComboBox;
	combo->addItem("Any", ANY_MODE_DATA_VALUE);

	for (const auto& [mode, name] : GAME_MODE_NAMES.entries)
		combo->addItem(QString::fromStdString(name), static_cast<int>(mode));

	const int wanted = selected.has_value() ? static_cast<int>(*selected) : ANY_MODE_DATA_VALUE;
	const int idx = combo->findData(wanted);
	if (idx >= 0)
		combo->setCurrentIndex(idx);

	return combo;
}

QComboBox* RLBotModeRoutingWidget::CreateTeamSizesCombo(const QString& initialPattern) const {
	auto* combo = new QComboBox;
	combo->setEditable(true);
	combo->setInsertPolicy(QComboBox::NoInsert);
	combo->addItems(CommonTeamSizePresets());
	combo->setCurrentText(initialPattern.isEmpty() ? QString("1v1") : initialPattern);
	combo->setToolTip("Enter <own>v<other> such as 1v1, 2v2, 1v3, 1vX, Xv2, or Any.");

	return combo;
}

void RLBotModeRoutingWidget::PopulateInitialRoutes(const std::vector<ExportSegmentRef>& initialSelected) {
	if (m_availableSegments.empty())
		return;

	std::vector<ExportSegmentRef> validSelected;

	for (const ExportSegmentRef& ref : initialSelected) {
		if (FindSegmentIndex(ref) >= 0)
			validSelected.push_back(ref);
	}

	if (validSelected.empty()) {
		const ExportSegmentChoice& first = m_availableSegments.front();
		const ExportSegmentRef firstRef{ first.buildName, first.versionId };
		m_defaultSegmentCombo->setCurrentIndex(0);
		AddRouteRow(first.gameMode, "1v1", firstRef);
		return;
	}

	// Pick the selected segment with the largest maxTeamSize as the default fallback.
	int bestFallbackIndex = FindSegmentIndex(validSelected.front());
	int bestMaxTeam = m_availableSegments[bestFallbackIndex].maxTeamSize;

	for (const ExportSegmentRef& ref : validSelected) {
		const int idx = FindSegmentIndex(ref);

		if (idx >= 0 && m_availableSegments[idx].maxTeamSize > bestMaxTeam) {
			bestFallbackIndex = idx;
			bestMaxTeam = m_availableSegments[idx].maxTeamSize;
		}
	}

	m_defaultSegmentCombo->setCurrentIndex(bestFallbackIndex);

	if (validSelected.size() == 1) {
		const ExportSegmentChoice& choice = m_availableSegments[bestFallbackIndex];
		const QString starterTeamSize = choice.maxTeamSize <= 2 ? SuggestTeamSizeForSegment(choice) : QString("1v1");
		AddRouteRow(choice.gameMode, starterTeamSize, validSelected.front());
		return;
	}

	for (const ExportSegmentRef& ref : validSelected) {
		const int idx = FindSegmentIndex(ref);
		const ExportSegmentChoice& choice = m_availableSegments[idx];
		AddRouteRow(choice.gameMode, SuggestTeamSizeForSegment(choice), ref);
	}
}

QStringList RLBotModeRoutingWidget::LoadSpec(const MultiModeExportSpec& spec) {
	m_routesTable->setRowCount(0);
	QStringList missingSegments;

	const int fallbackIdx = FindSegmentIndex(spec.defaultSegment);

	if (fallbackIdx >= 0) {
		m_defaultSegmentCombo->setCurrentIndex(fallbackIdx);
	} else if (!spec.defaultSegment.buildName.empty() || !spec.defaultSegment.versionId.empty()) {
		missingSegments << ("Fallback (" + FormatSegmentRef(spec.defaultSegment) + ")");
		if (m_defaultSegmentCombo->count() > 0)
			m_defaultSegmentCombo->setCurrentIndex(0);
	}

	for (size_t i = 0; i < spec.routes.size(); ++i) {
		const MultiModeExportRoute& route = spec.routes[i];

		if (FindSegmentIndex(route.segment) < 0)
			missingSegments << QString("Row %1 (%2)").arg(i + 1).arg(FormatSegmentRef(route.segment));

		const RLBotTeamSizePattern pattern{ route.ownTeamSize, route.otherTeamSize };
		AddRouteRow(route.gameMode, QString::fromStdString(pattern.Format()), route.segment);
	}

	if (missingSegments.isEmpty()) {
		m_missingSegmentsLabel->clear();
		m_missingSegmentsLabel->setVisible(false);
	} else {
		m_missingSegmentsLabel->setText(
			"Some saved segments in this export are no longer available and fell back to the first segment: " +
			missingSegments.join(", ") + "."
		);
		m_missingSegmentsLabel->setVisible(true);
	}

	return missingSegments;
}

void RLBotModeRoutingWidget::AddRouteRow(
	std::optional<RocketSim::GameMode> mode,
	const QString& teamSizes,
	const ExportSegmentRef& segment
) {
	const int row = m_routesTable->rowCount();
	m_routesTable->insertRow(row);
	m_routesTable->setRowHeight(row, ROUTE_ROW_HEIGHT);

	QComboBox* modeCombo = CreateGameModeCombo(mode);
	QComboBox* teamCombo = CreateTeamSizesCombo(teamSizes);
	QComboBox* segmentCombo = CreateSegmentCombo(segment);
	auto* removeBtn = new QPushButton("Remove", m_routesTable);

	m_routesTable->setCellWidget(row, GameModeCol, modeCombo);
	m_routesTable->setCellWidget(row, TeamSizesCol, teamCombo);
	m_routesTable->setCellWidget(row, SegmentCol, segmentCombo);
	m_routesTable->setCellWidget(row, RemoveCol, removeBtn);

	connect(removeBtn, &QPushButton::clicked, this, [this, removeBtn]() {
		for (int r = 0; r < m_routesTable->rowCount(); ++r) {
			if (m_routesTable->cellWidget(r, RemoveCol) == removeBtn) {
				m_routesTable->removeRow(r);
				return;
			}
		}
	});
}

MultiModeExportSpec RLBotModeRoutingWidget::BuildSpec() const {
	MultiModeExportSpec spec = {};
	const int defaultIdx = m_defaultSegmentCombo->currentIndex();

	if (defaultIdx >= 0 && defaultIdx < static_cast<int>(m_availableSegments.size())) {
		spec.defaultSegment.buildName = m_availableSegments[defaultIdx].buildName;
		spec.defaultSegment.versionId = m_availableSegments[defaultIdx].versionId;
	}

	for (int row = 0; row < m_routesTable->rowCount(); ++row) {
		auto* modeCombo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, GameModeCol));
		auto* teamCombo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, TeamSizesCol));
		auto* segmentCombo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, SegmentCol));
		if (!modeCombo || !teamCombo || !segmentCombo)
			continue;

		const int segIdx = segmentCombo->currentIndex();
		if (segIdx < 0 || segIdx >= static_cast<int>(m_availableSegments.size()))
			continue;

		MultiModeExportRoute route = {};
		const int modeValue = modeCombo->currentData().toInt();
		if (modeValue != ANY_MODE_DATA_VALUE)
			route.gameMode = static_cast<RocketSim::GameMode>(modeValue);

		RLBotTeamSizePattern pattern = {};

		if (RLBotTeamSizePattern::TryParse(teamCombo->currentText().trimmed().toStdString(), pattern)) {
			route.ownTeamSize = pattern.ownTeamSize;
			route.otherTeamSize = pattern.otherTeamSize;
		}

		route.segment.buildName = m_availableSegments[segIdx].buildName;
		route.segment.versionId = m_availableSegments[segIdx].versionId;
		spec.routes.push_back(std::move(route));
	}

	return spec;
}

bool RLBotModeRoutingWidget::Validate(QString& errorOut) const {
	if (m_availableSegments.empty()) {
		errorOut = "No exportable segments with checkpoints are available for this agent.";
		return false;
	}

	const int defaultIdx = m_defaultSegmentCombo->currentIndex();

	if (defaultIdx < 0 || defaultIdx >= static_cast<int>(m_availableSegments.size())) {
		errorOut = "Choose a fallback model.";
		return false;
	}

	std::map<std::tuple<int, int, int>, int> seenRoutes;

	for (int row = 0; row < m_routesTable->rowCount(); ++row) {
		auto* modeCombo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, GameModeCol));
		auto* teamCombo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, TeamSizesCol));
		auto* segmentCombo = qobject_cast<QComboBox*>(m_routesTable->cellWidget(row, SegmentCol));
		if (!modeCombo || !teamCombo || !segmentCombo)
			continue;

		RLBotTeamSizePattern pattern = {};
		std::string parseError;
		const QString rawTeam = teamCombo->currentText().trimmed();

		if (!RLBotTeamSizePattern::TryParse(rawTeam.toStdString(), pattern, &parseError)) {
			errorOut = QString("Row %1 has an invalid team-size pattern: %2")
						   .arg(row + 1)
						   .arg(QString::fromStdString(parseError));
			return false;
		}

		const int modeValue = modeCombo->currentData().toInt();
		const auto routeKey = std::make_tuple(modeValue, pattern.ownTeamSize, pattern.otherTeamSize);
		const auto [it, inserted] = seenRoutes.emplace(routeKey, row + 1);

		if (!inserted) {
			errorOut = QString("Row %1 duplicates the route in row %2 (%3 %4).")
						   .arg(row + 1)
						   .arg(it->second)
						   .arg(modeCombo->currentText())
						   .arg(QString::fromStdString(pattern.Format()));
			return false;
		}

		const int segIdx = segmentCombo->currentIndex();

		if (segIdx < 0 || segIdx >= static_cast<int>(m_availableSegments.size())) {
			errorOut = QString("Row %1 must select a segment.").arg(row + 1);
			return false;
		}

		const ExportSegmentChoice& chosen = m_availableSegments[segIdx];
		const int requiredMax = std::max(pattern.ownTeamSize, pattern.otherTeamSize);

		if (requiredMax > 0 && requiredMax > chosen.maxTeamSize) {
			errorOut = QString("Row %1 maps %2 to %3/%4, whose saved max team size is %5.")
						   .arg(row + 1)
						   .arg(QString::fromStdString(pattern.Format()))
						   .arg(QString::fromStdString(chosen.buildName))
						   .arg(QString::fromStdString(chosen.versionId))
						   .arg(chosen.maxTeamSize);
			return false;
		}
	}

	return true;
}

int RLBotModeRoutingWidget::RouteRowCount() const {
	return m_routesTable ? m_routesTable->rowCount() : 0;
}

QString RLBotModeRoutingWidget::MissingSegmentsWarning() const {
	return m_missingSegmentsLabel ? m_missingSegmentsLabel->text() : QString();
}

RLBotMultiModeExportDialog::RLBotMultiModeExportDialog(
	const QString& agentName,
	const std::vector<ExportSegmentChoice>& availableSegments,
	const std::vector<ExportSegmentRef>& initialSelected,
	const std::vector<LocalMultiModeRLBotExportInfo>& existingExports,
	QWidget* parent
)
		: QDialog(parent)
		, m_defaultExportName(agentName + " Multi-Mode")
		, m_existingExports(existingExports) {
	setWindowTitle("Multi-Mode RLBot Export");
	resize(MULTI_MODE_DIALOG_WIDTH, MULTI_MODE_DIALOG_HEIGHT);

	auto* layout = new QVBoxLayout(this);

	auto* description = new QLabel(
		"Export one local RLBot bot that picks a segment based on the live game mode and team sizes.",
		this
	);
	description->setWordWrap(true);
	layout->addWidget(description);

	auto* form = new QFormLayout;

	if (!m_existingExports.empty()) {
		auto* existingRow = new QHBoxLayout;
		m_existingCombo = new QComboBox(this);
		m_existingCombo->addItem("New Multi-Mode Export");

		for (const LocalMultiModeRLBotExportInfo& existing : m_existingExports)
			m_existingCombo->addItem(QString::fromStdString(existing.exportName));

		m_removeExistingBtn = new QPushButton("Remove Export", this);
		m_removeExistingBtn->setEnabled(false);

		existingRow->addWidget(m_existingCombo, 1);
		existingRow->addWidget(m_removeExistingBtn);
		form->addRow("Existing:", existingRow);

		connect(
			m_existingCombo,
			qOverload<int>(&QComboBox::currentIndexChanged),
			this,
			&RLBotMultiModeExportDialog::OnExistingExportChanged
		);
		connect(m_removeExistingBtn, &QPushButton::clicked, this, &RLBotMultiModeExportDialog::OnRemoveExistingClicked);
	}

	m_nameEdit = new QLineEdit(m_defaultExportName, this);
	m_nameEdit->setToolTip("Display name and export folder for this multi-mode RLBot bot.");
	form->addRow("Bot Name:", m_nameEdit);
	layout->addLayout(form);

	auto* routingGroup = new QGroupBox("Model Routing", this);
	auto* routingLayout = new QVBoxLayout(routingGroup);
	m_routingWidget = new RLBotModeRoutingWidget(availableSegments, initialSelected, routingGroup);
	m_initialSpec = m_routingWidget->BuildSpec();
	routingLayout->addWidget(m_routingWidget);
	layout->addWidget(routingGroup, 1);

	auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
	buttons->button(QDialogButtonBox::Ok)->setText("Export to RLBot");
	layout->addWidget(buttons);

	connect(buttons->button(QDialogButtonBox::Ok), &QPushButton::clicked, this, &RLBotMultiModeExportDialog::OnAcceptClicked);
	connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

QString RLBotMultiModeExportDialog::ExportName() const {
	return m_nameEdit->text().trimmed();
}

MultiModeExportSpec RLBotMultiModeExportDialog::ExportSpec() const {
	return m_routingWidget->BuildSpec();
}

void RLBotMultiModeExportDialog::OnExistingExportChanged(int index) {
	const bool isExisting = index > 0 && index - 1 < static_cast<int>(m_existingExports.size());

	if (m_removeExistingBtn)
		m_removeExistingBtn->setEnabled(isExisting);

	if (!isExisting) {
		m_nameEdit->setText(m_defaultExportName);
		m_routingWidget->LoadSpec(m_initialSpec);
		return;
	}

	const LocalMultiModeRLBotExportInfo& chosen = m_existingExports[index - 1];
	m_nameEdit->setText(QString::fromStdString(chosen.exportName));
	m_routingWidget->LoadSpec(chosen.spec);
}

void RLBotMultiModeExportDialog::OnRemoveExistingClicked() {
	if (!m_existingCombo)
		return;

	const int index = m_existingCombo->currentIndex();
	if (index <= 0 || index - 1 >= static_cast<int>(m_existingExports.size()))
		return;

	const QString exportName = QString::fromStdString(m_existingExports[index - 1].exportName);
	const QMessageBox::StandardButton answer = QMessageBox::question(
		this,
		"Remove Multi-Mode RLBot Export",
		QString("Remove multi-mode RLBot export \"%1\"?").arg(exportName),
		QMessageBox::Yes | QMessageBox::Cancel,
		QMessageBox::Cancel
	);
	if (answer != QMessageBox::Yes)
		return;

	m_removedExportName = exportName;
	accept();
}

void RLBotMultiModeExportDialog::OnAcceptClicked() {
	if (m_nameEdit->text().trimmed().isEmpty()) {
		QMessageBox::information(this, "Multi-Mode RLBot Export", "Bot name is required.");
		return;
	}

	QString validationError;

	if (!m_routingWidget->Validate(validationError)) {
		QMessageBox::information(this, "Multi-Mode RLBot Export", validationError);
		return;
	}

	m_removedExportName.clear();
	accept();
}

SubmittalExportDialog::SubmittalExportDialog(
	const SubmittalBotMetadata& defaults,
	const std::vector<ExportSegmentChoice>& availableSegments,
	const std::vector<ExportSegmentRef>& initialSelected,
	bool startInMultiMode,
	QWidget* parent
)
		: QDialog(parent)
		, m_hasMultipleInitialSegments(initialSelected.size() > 1) {
	setWindowTitle("Submittal Bot Details");

	const bool effectiveMultiMode = startInMultiMode && !availableSegments.empty();

	m_selectedParent = QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation);
	if (m_selectedParent.isEmpty())
		m_selectedParent = QDir::homePath();

	// Construct controls.
	auto* explanation = new QLabel(
		"Choose the identity and metadata written to rlbot/bot.toml. "
		"The export folder and Bob project will use the bot name.",
		this
	);
	m_nameEdit = new QLineEdit(QString::fromStdString(defaults.name), this);
	m_folderEdit = new QLineEdit(this);
	m_browseFolderBtn = new QPushButton("Browse...", this);
	m_agentIdEdit = new QLineEdit(QString::fromStdString(defaults.agentId), this);
	m_developerEdit = new QLineEdit(QString::fromStdString(defaults.developer), this);
	m_languageEdit = new QLineEdit(QString::fromStdString(defaults.language), this);
	m_funFactEdit = new QLineEdit(QString::fromStdString(defaults.funFact), this);
	m_sourceLinkEdit = new QLineEdit(QString::fromStdString(defaults.sourceLink), this);
	m_tagsEdit = new QLineEdit(JoinSubmittalTags(defaults.tags), this);
	m_descriptionEdit = new QPlainTextEdit(QString::fromStdString(defaults.description), this);
	m_hivemindCheck = new QCheckBox("Team batching (hive mind)", this);
	m_gpuCheck = new QCheckBox("GPU inference", this);
	m_multiModeCheck = new QCheckBox("Route different models by game mode / team size", this);
	m_singleModeSegmentNote = new QLabel(this);
	m_routingGroup = new QGroupBox("Multi-Mode Model Routing", this);
	m_routingWidget = new RLBotModeRoutingWidget(availableSegments, initialSelected, m_routingGroup);
	auto* managedFields = new QLabel(
		"Run commands and loadout/logo paths are managed automatically so the package stays portable.",
		this
	);
	auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);

	// Configure control properties.
	explanation->setWordWrap(true);
	m_folderEdit->setReadOnly(true);
	m_folderEdit->setToolTip("The complete package path. Use Browse to choose its parent folder.");
	m_agentIdEdit->setToolTip("A unique RLBot identifier, usually Developer/BotName.");
	m_tagsEdit->setPlaceholderText("Comma-separated tags, for example: 1v1, teamplay");
	m_descriptionEdit->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
	m_descriptionEdit->setFixedHeight(DESCRIPTION_FIELD_HEIGHT);
	m_descriptionEdit->setLineWrapMode(QPlainTextEdit::WidgetWidth);
	m_hivemindCheck->setChecked(defaults.hivemind);
	m_hivemindCheck->setToolTip(
		"Run matching teammates together to share one model and batch their decisions. "
		"Each car keeps its own controls. Different models must use different Agent IDs."
	);
	m_gpuCheck->setChecked(defaults.useGPU);
	m_gpuCheck->setToolTip(
		"Windows with an NVIDIA GPU and shared CUDA LibTorch. "
		"Leave unchecked for the RLBot bot pack, which only builds CPU packages (Windows and Linux)."
	);
	m_multiModeCheck->setChecked(effectiveMultiMode);
	m_multiModeCheck->setEnabled(!availableSegments.empty());
	m_multiModeCheck->setToolTip(
		"Bundle multiple segments into one RLBot executable that selects a model for each game mode and team size."
	);
	m_singleModeSegmentNote->setWordWrap(true);
	m_singleModeSegmentNote->setProperty(ForgeGUI::TextRoleProperty, "muted");

	if (m_hasMultipleInitialSegments) {
		m_singleModeSegmentNote->setText(
			"Single-model export will package the first selected segment: " +
			FormatSegmentRef(initialSelected.front()) + "."
		);
	}

	managedFields->setWordWrap(true);
	managedFields->setProperty(ForgeGUI::TextRoleProperty, "muted");

	// Assemble layout.
	auto* layout = new QVBoxLayout(this);
	layout->addWidget(explanation);

	auto* folderRow = new QHBoxLayout;
	folderRow->addWidget(m_folderEdit, 1);
	folderRow->addWidget(m_browseFolderBtn);

	auto* form = new QFormLayout;
	form->addRow("Bot Name:", m_nameEdit);
	form->addRow("Export To:", folderRow);
	form->addRow("Agent ID:", m_agentIdEdit);
	form->addRow("Developer:", m_developerEdit);
	form->addRow("Description:", m_descriptionEdit);
	form->addRow("Fun Fact:", m_funFactEdit);
	form->addRow("Source Link:", m_sourceLinkEdit);
	form->addRow("Language:", m_languageEdit);
	form->addRow("Tags:", m_tagsEdit);
	form->addRow("Team Inference:", m_hivemindCheck);
	form->addRow("Device:", m_gpuCheck);
	form->addRow("Models:", m_multiModeCheck);
	layout->addLayout(form);
	layout->addWidget(m_singleModeSegmentNote);

	auto* routingLayout = new QVBoxLayout(m_routingGroup);
	routingLayout->addWidget(m_routingWidget);
	layout->addWidget(m_routingGroup, 1);
	layout->addWidget(managedFields);
	layout->addWidget(buttons);

	UpdateExportPath();
	UpdateMultiModeVisibility(effectiveMultiMode);

	// Wire signals.
	connect(m_agentIdEdit, &QLineEdit::textEdited, this, [this](const QString&) { m_agentIdEdited = true; });
	connect(m_nameEdit, &QLineEdit::textEdited, this, [this](const QString& text) {
		const std::string botName = text.trimmed().toStdString();
		UpdateExportPath();
		if (!m_agentIdEdited)
			m_agentIdEdit->setText(QString::fromStdString(RocketForgeTraining::MakeSubmittalAgentId(botName)));
	});
	connect(m_browseFolderBtn, &QPushButton::clicked, this, [this]() {
		const QString selected = QFileDialog::getExistingDirectory(
			this,
			"Select Parent Folder for Submittal Export",
			m_selectedParent,
			QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks
		);
		if (selected.isEmpty())
			return;
		m_selectedParent = QDir::cleanPath(selected);
		UpdateExportPath();
	});
	connect(m_multiModeCheck, &QCheckBox::toggled, this, &SubmittalExportDialog::UpdateMultiModeVisibility);
	connect(buttons->button(QDialogButtonBox::Ok), &QPushButton::clicked, this, &SubmittalExportDialog::OnAcceptClicked);
	connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

bool SubmittalExportDialog::IsMultiModeEnabled() const {
	return m_multiModeCheck && m_multiModeCheck->isChecked();
}

void SubmittalExportDialog::SetMultiModeEnabled(bool enabled) {
	if (m_multiModeCheck)
		m_multiModeCheck->setChecked(enabled);
}

SubmittalBotMetadata SubmittalExportDialog::Metadata() const {
	SubmittalBotMetadata metadata = {};
	metadata.name = m_nameEdit->text().trimmed().toStdString();
	metadata.agentId = m_agentIdEdit->text().trimmed().toStdString();
	metadata.developer = m_developerEdit->text().trimmed().toStdString();
	metadata.description = m_descriptionEdit->toPlainText().trimmed().toStdString();
	metadata.funFact = m_funFactEdit->text().trimmed().toStdString();
	metadata.sourceLink = m_sourceLinkEdit->text().trimmed().toStdString();
	metadata.language = m_languageEdit->text().trimmed().toStdString();
	metadata.tags = ParseSubmittalTags(m_tagsEdit->text());
	metadata.hivemind = m_hivemindCheck->isChecked();
	metadata.useGPU = m_gpuCheck->isChecked();

	return metadata;
}

std::filesystem::path SubmittalExportDialog::OutputParent() const {
	return std::filesystem::path(m_selectedParent.toStdWString());
}

MultiModeExportSpec SubmittalExportDialog::RoutingSpec() const {
	return m_routingWidget->BuildSpec();
}

void SubmittalExportDialog::UpdateExportPath() {
	const QString folderName = QString::fromStdString(
		RocketForgeTraining::MakeSubmittalExportFolderName(m_nameEdit->text().trimmed().toStdString())
	);
	m_folderEdit->setText(QDir::toNativeSeparators(QDir(m_selectedParent).filePath(folderName)));
	m_folderEdit->setCursorPosition(0);
}

void SubmittalExportDialog::UpdateMultiModeVisibility(bool enabled) {
	m_routingGroup->setVisible(enabled);
	m_singleModeSegmentNote->setVisible(!enabled && m_hasMultipleInitialSegments);

	if (enabled)
		resize(SUBMITTAL_MULTI_WIDTH, SUBMITTAL_MULTI_HEIGHT);
	else
		resize(SUBMITTAL_SINGLE_WIDTH, SUBMITTAL_SINGLE_HEIGHT);
}

void SubmittalExportDialog::OnAcceptClicked() {
	if (m_nameEdit->text().trimmed().isEmpty()) {
		QMessageBox::information(this, "Submittal Bot Details", "Bot name is required.");
		return;
	}

	if (m_agentIdEdit->text().trimmed().isEmpty()) {
		QMessageBox::information(this, "Submittal Bot Details", "Agent ID is required.");
		return;
	}

	if (IsMultiModeEnabled()) {
		QString validationError;

		if (!m_routingWidget->Validate(validationError)) {
			QMessageBox::information(this, "Submittal Bot Details", validationError);
			return;
		}
	}

	accept();
}
