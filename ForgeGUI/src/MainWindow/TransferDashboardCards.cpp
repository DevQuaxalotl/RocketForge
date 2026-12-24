#include "MainWindow/TransferDashboardCards.h"

#include "FormatUtils.h"
#include "MainWindow/DashboardFormatting.h"
#include "MainWindow/MetricCardLayout.h"

#include <RocketForgeLearner/Transfer/TransferLearnConfig.h>

#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QStyle>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

using namespace ForgeGUI;

namespace {
    const QString MATCHES_PREFIX = "Transfer/Matches/";
    const QString FISHER_PREFIX = "Optimizer/Fisher ";
    const QString NEXT_EVALUATION = "Transfer/Next Evaluation";
    const QString TRANSFER_TIMESTEPS = "Transfer/Timesteps";
    const QString NO_VALUE = QString::fromUtf8("—");

    /** Evaluations each mode's series shows. */
    constexpr int SERIES_LENGTH = 5;

    /** Matches the skill-test duration smoothing, so both parts of the ETA settle at the same pace. */
    constexpr double EVALUATION_SECONDS_SMOOTHING = 0.25;

    constexpr int PERCENT = 100;
    constexpr int PERCENT_DECIMALS = 1;
    constexpr int CARD_MARGIN = 8;
    constexpr int ROW_SPACING = 2;
    constexpr int COLUMN_GAP = 16;
    constexpr int WORD_GAP = 6;
    constexpr int OWN_LINE_INDENT = 16;

    /** Each row takes a name column and a value column; the Imitation card holds two such pairs per line. */
    constexpr int COLUMNS_PER_ROW = 2;

    /** A label that drops the start of its text when it is too narrow, so a series keeps its newest values in view. */
    class LeftElidedLabel : public QLabel {
    public:
        using QLabel::QLabel;

        QSize minimumSizeHint() const override { return {0, QLabel::minimumSizeHint().height()}; }

    protected:
        void paintEvent(QPaintEvent*) override {
            QPainter painter(this);
            const QRect area = contentsRect();
            const QString shown = fontMetrics().elidedText(text(), Qt::ElideLeft, area.width());
            style()->drawItemText(&painter, area, int(alignment()), palette(), isEnabled(), shown, foregroundRole());
        }
    };

    QString PercentText(double fraction) {
        return QString::number(fraction * PERCENT, 'f', PERCENT_DECIMALS) + "%";
    }

    long long RoundedPercent(double fraction) {
        return std::llround(fraction * PERCENT);
    }

    QString GoalShareText(const std::optional<double>& goalShare) {
        return goalShare ? QString::number(RoundedPercent(*goalShare)) + "%" : NO_VALUE;
    }

    QGridLayout* MakeCardGrid(QGroupBox* card) {
        auto* grid = new QGridLayout(card);
        grid->setVerticalSpacing(ROW_SPACING);
        grid->setContentsMargins(CARD_MARGIN, CARD_MARGIN, CARD_MARGIN, CARD_MARGIN);

        return grid;
    }

    /** The first row below everything already in the grid. */
    int NextFreeRow(const QGridLayout* grid) {
        int nextRow = 0;

        for (int i = 0; i < grid->count(); ++i) {
            int row = 0;
            int column = 0;
            int rowSpan = 0;
            int columnSpan = 0;
            grid->getItemPosition(i, &row, &column, &rowSpan, &columnSpan);
            nextRow = std::max(nextRow, row + rowSpan);
        }

        return nextRow;
    }

    void Repolish(QWidget* widget) {
        widget->style()->unpolish(widget);
        widget->style()->polish(widget);
    }
}

const std::vector<TransferDashboardCards::RowSpec>& TransferDashboardCards::RowSpecs() {
    // clang-format off
    static const std::vector<RowSpec> specs = {
        {"Transfer/Learn Loss",                  "Loss:",                      Format::Number,        Place::Imitation, 0, 0, false},
        {"Transfer/Student Episode Loss",        "Student-episode loss:",      Format::Number,        Place::Imitation, 0, 1, false},
        {"Transfer/Learn Accuracy",              "Agreement:",                 Format::Percent,       Place::Imitation, 1, 0, false},
        {"Transfer/Student Episode Accuracy",    "Student-episode agreement:", Format::Percent,       Place::Imitation, 1, 1, false},
        {"Transfer/Optimizer Steps",             "Optimizer steps:",           Format::Number,        Place::Imitation, 2, 0, false},
        {"Optimizer/Fisher Penalty",             "Fisher penalty:",            Format::Number,        Place::Imitation, 3, 0, false},
        {"Optimizer/Fisher Grad Share",          "Fisher grad share:",         Format::Percent,       Place::Imitation, 3, 1, false},
        {"Transfer/Timesteps",                   "Transfer steps:",            Format::Timesteps,     Place::Progress,  0, 0, false},
        {"Transfer/Student Episode Probability", "Student episode chance:",    Format::StudentChance, Place::Progress,  1, 0, false},
        {"Transfer/Student Played Fraction",     "Student control:",           Format::Percent,       Place::Progress,  3, 0, false},
        {"Transfer/Supervised Rows",             "Supervised rows:",           Format::Number,        Place::Collect,   0, 0, false},
        {"Transfer/Skipped Rows",                "Skipped rows:",              Format::Number,        Place::Collect,   1, 0, false},
        {"Transfer/Evaluation Time",             "Teacher matches:",           Format::Number,        Place::Timing,    0, 0, true},
    };

    // clang-format on

    return specs;
}

TransferDashboardCards::TransferDashboardCards(QWidget* parent, QGridLayout* collectGrid, QGridLayout* timingGrid) {
    m_matchesCard = new QGroupBox("Teacher matches", parent);
    m_imitationCard = new QGroupBox("Imitation", parent);
    m_progressCard = new QGroupBox("Transfer progress", parent);
    m_firstMatchLabel = new QLabel(m_matchesCard);

    m_matchesCard->setObjectName("transferMatchesGroup");
    m_imitationCard->setObjectName("transferImitationGroup");
    m_progressCard->setObjectName("transferProgressGroup");
    m_firstMatchLabel->setObjectName("transferFirstMatchLabel");

    for (QGroupBox* card : {m_matchesCard, m_imitationCard, m_progressCard}) {
        ConfigureMetricGroup(card);
        card->hide();
    }

    m_matchesLayout = new QVBoxLayout(m_matchesCard);
    m_matchesLayout->setContentsMargins(CARD_MARGIN, CARD_MARGIN, CARD_MARGIN, ROW_SPACING);
    m_matchesLayout->setSpacing(ROW_SPACING);
    m_matchesLayout->addWidget(m_firstMatchLabel);
    m_matchesLayout->addStretch(1);

    QGridLayout* imitationGrid = MakeCardGrid(m_imitationCard);
    QGridLayout* progressGrid = MakeCardGrid(m_progressCard);
    const int firstCollectRow = NextFreeRow(collectGrid);
    const int firstTimingRow = NextFreeRow(timingGrid);

    // The Imitation card spans two card columns, so it shows its rows as two name-value pairs per line.
    const int valueStretch = 1;
    imitationGrid->setColumnStretch(1, valueStretch);
    imitationGrid->setColumnStretch(COLUMNS_PER_ROW + 1, valueStretch);
    imitationGrid->setColumnMinimumWidth(COLUMNS_PER_ROW, COLUMN_GAP);

    m_rows.reserve(RowSpecs().size());

    for (const RowSpec& spec : RowSpecs()) {
        QGridLayout* grid = imitationGrid;
        int row = spec.row;
        const char* objectName = "transferImitationValueLabel";

        if (spec.place == Place::Progress) {
            grid = progressGrid;
            objectName = "transferProgressValueLabel";
        } else if (spec.place == Place::Collect) {
            grid = collectGrid;
            row += firstCollectRow;
            objectName = "transferCollectValueLabel";
        } else if (spec.place == Place::Timing) {
            grid = timingGrid;
            row += firstTimingRow;
            objectName = "transferTimingValueLabel";
        }

        Row cardRow;
        cardRow.spec = &spec;
        cardRow.name = new QLabel(spec.name, grid->parentWidget());
        cardRow.value = MakeMetricValueLabel(objectName, grid->parentWidget());

        // The chance and its "(full at 1B)" note are wider than a card's value column, so they get a line of their own.
        if (spec.format == Format::StudentChance) {
            const int rowSpan = 1;
            cardRow.value->setIndent(OWN_LINE_INDENT);
            grid->addWidget(cardRow.name, row, 0, rowSpan, COLUMNS_PER_ROW);
            grid->addWidget(cardRow.value, row + 1, 0, rowSpan, COLUMNS_PER_ROW);
        } else {
            grid->addWidget(cardRow.name, row, spec.column * COLUMNS_PER_ROW);
            grid->addWidget(cardRow.value, row, spec.column * COLUMNS_PER_ROW + 1);
        }

        m_rows.push_back(cardRow);
    }

    for (QGridLayout* grid : {imitationGrid, progressGrid, collectGrid, timingGrid})
        PinGridRowsToTop(grid);

    Reset();
}

void TransferDashboardCards::SetVisible(bool transferRun) {
    m_visible = transferRun;
    for (QGroupBox* card : {m_matchesCard, m_imitationCard, m_progressCard})
        card->setVisible(transferRun);

    UpdateRowVisibility();
}

bool TransferDashboardCards::HandleMetric(const QString& key, const QString& rawValue) {
    if (key.startsWith(FISHER_PREFIX) && !m_visible)
        return false;

    if (key.startsWith(MATCHES_PREFIX))
        return HandleMatchMetric(key, rawValue);

    if (key == NEXT_EVALUATION) {
        quint64 next = 0;

        if (ParseMetricTimesteps(rawValue, next)) {
            if (m_nextEvaluation && next > *m_nextEvaluation)
                m_evaluationInterval = next - *m_nextEvaluation;
            m_nextEvaluation = next;
            UpdateMatchesTitle();
        }

        return true;
    }

    const auto row = std::find_if(m_rows.begin(), m_rows.end(), [&](const Row& candidate) { return key == candidate.spec->key; });

    if (row == m_rows.end())
        return false;

    row->value->setText(FormatValue(row->spec->format, key, rawValue));
    row->reportedThisReport = true;

    const std::optional<double> value = ParseMetricNumber(rawValue);

    if (key == TRANSFER_TIMESTEPS && value && *value >= 0.0)
        m_transferTimesteps = static_cast<quint64>(std::llround(*value));

    if (row->spec->evaluationOnly && value && *value > 0.0) {
        m_smoothedEvaluationSeconds = m_smoothedEvaluationSeconds == 0.0
            ? *value
            : EVALUATION_SECONDS_SMOOTHING * *value + (1.0 - EVALUATION_SECONDS_SMOOTHING) * m_smoothedEvaluationSeconds;
    }

    if (key.startsWith(FISHER_PREFIX) && !m_fisherReported) {
        m_fisherReported = true;
        UpdateRowVisibility();
    }

    return true;
}

bool TransferDashboardCards::HandleMatchMetric(const QString& key, const QString& rawValue) {
    // Transfer/Matches/<mode>/<field>
    const QStringList parts = key.split('/');
    const int partCount = 4;

    if (parts.size() != partCount)
        return false;

    const QString& mode = parts[2];
    const QString& field = parts[3];
    const std::optional<double> value = ParseMetricNumber(rawValue);
    const int count = value ? static_cast<int>(std::llround(*value)) : 0;
    PendingEvaluation& evaluation = m_pendingEvaluations[mode];

    if (field == "Games")
        evaluation.gamesArrived = true;
    else if (field == "Wins")
        evaluation.wins = count;
    else if (field == "Draws")
        evaluation.draws = count;
    else if (field == "Losses")
        evaluation.losses = count;
    else if (field == "Goal Share")
        evaluation.goalShare = value;
    else
        return false;

    return true;
}

void TransferDashboardCards::BeginReport() {
    for (Row& row : m_rows)
        row.reportedThisReport = false;

    m_pendingEvaluations.clear();
}

void TransferDashboardCards::FinishReport() {
    for (Row& row : m_rows) {
        if (!row.reportedThisReport && !row.spec->evaluationOnly)
            row.value->setText(NO_VALUE);
    }

    for (auto it = m_pendingEvaluations.cbegin(); it != m_pendingEvaluations.cend(); ++it) {
        if (it->gamesArrived)
            AddEvaluation(it.key(), *it);
    }

    m_pendingEvaluations.clear();
}

void TransferDashboardCards::Reset() {
    for (Row& row : m_rows) {
        row.value->setText(NO_VALUE);
        row.reportedThisReport = false;
    }

    for (MatchMode& mode : m_modes)
        delete mode.container;

    m_modes.clear();
    m_pendingEvaluations.clear();
    m_fisherReported = false;
    m_transferTimesteps.reset();
    m_nextEvaluation.reset();
    m_evaluationInterval = 0;
    m_smoothedEvaluationSeconds = 0.0;

    m_firstMatchLabel->show();
    UpdateMatchesTitle();
    UpdateRowVisibility();
}

double TransferDashboardCards::RemainingEvaluationSeconds(quint64 remainingTimesteps) const {
    if (m_smoothedEvaluationSeconds <= 0.0 || m_evaluationInterval == 0 || !m_nextEvaluation || !m_transferTimesteps)
        return 0.0;

    const quint64 untilNext = *m_nextEvaluation > *m_transferTimesteps ? *m_nextEvaluation - *m_transferTimesteps : 0;

    if (untilNext > remainingTimesteps)
        return 0.0;

    const quint64 evaluationsLeft = 1 + (remainingTimesteps - untilNext) / m_evaluationInterval;

    return static_cast<double>(evaluationsLeft) * m_smoothedEvaluationSeconds;
}

QStringList TransferDashboardCards::ReadKeys() {
    QStringList keys;
    for (const RowSpec& spec : RowSpecs())
        keys << spec.key;

    keys << NEXT_EVALUATION;

    return keys;
}

QString TransferDashboardCards::FormatValue(Format format, const QString& key, const QString& rawValue) {
    const std::optional<double> value = ParseMetricNumber(rawValue);

    if (!value || format == Format::Number)
        return FormatTrainingMetric(key, rawValue);

    if (format == Format::Percent)
        return PercentText(*value);

    if (format == Format::Timesteps)
        return FormatShortTimesteps(static_cast<quint64>(std::llround(std::max(0.0, *value))));

    const quint64 fade = RocketForge::TransferLearnConfig::FADE_TIMESTEPS;

    return QString("%1 (full at %2)").arg(PercentText(*value), FormatShortTimesteps(fade));
}

void TransferDashboardCards::AddEvaluation(const QString& mode, const PendingEvaluation& evaluation) {
    MatchMode& matchMode = ModeWidgets(mode);
    matchMode.wins = evaluation.wins;
    matchMode.draws = evaluation.draws;
    matchMode.losses = evaluation.losses;
    matchMode.goalShares.append(evaluation.goalShare);
    while (matchMode.goalShares.size() > SERIES_LENGTH)
        matchMode.goalShares.removeFirst();

    ShowMatchMode(matchMode);
    m_firstMatchLabel->hide();
}

TransferDashboardCards::MatchMode& TransferDashboardCards::ModeWidgets(const QString& mode) {
    if (m_modes.contains(mode))
        return m_modes[mode];

    MatchMode& matchMode = m_modes[mode];
    matchMode.container = new QWidget(m_matchesCard);
    auto* modeLabel = new QLabel(mode, matchMode.container);
    matchMode.goalShare = new QLabel(matchMode.container);
    matchMode.change = new QLabel(matchMode.container);
    matchMode.record = new QLabel(matchMode.container);
    matchMode.series = new LeftElidedLabel(matchMode.container);

    modeLabel->setObjectName("transferMatchModeLabel");
    matchMode.goalShare->setObjectName("transferGoalShareLabel");
    matchMode.change->setObjectName("transferGoalShareChangeLabel");
    matchMode.record->setObjectName("transferMatchRecordLabel");
    matchMode.series->setObjectName("transferGoalShareSeriesLabel");
    matchMode.series->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    matchMode.series->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);

    auto* lines = new QVBoxLayout(matchMode.container);
    auto* headline = new QHBoxLayout;
    auto* details = new QHBoxLayout;
    lines->setContentsMargins(0, 0, 0, 0);
    lines->setSpacing(0);
    headline->setSpacing(WORD_GAP);
    details->setSpacing(WORD_GAP);
    headline->addWidget(modeLabel);
    headline->addWidget(matchMode.goalShare);
    headline->addStretch(1);
    headline->addWidget(matchMode.change);
    details->addWidget(matchMode.record);
    details->addWidget(matchMode.series, 1);
    lines->addLayout(headline);
    lines->addLayout(details);

    // QMap keeps the modes sorted, so the new mode's index among them is its place in the card.
    m_matchesLayout->insertWidget(static_cast<int>(std::distance(m_modes.begin(), m_modes.find(mode))), matchMode.container);
    matchMode.container->setVisible(true);

    return matchMode;
}

void TransferDashboardCards::ShowMatchMode(MatchMode& mode) {
    const std::optional<double> latest = mode.goalShares.back();
    mode.goalShare->setText("goal share " + GoalShareText(latest));

    QString change;
    QString trend;

    if (mode.goalShares.size() > 1 && latest && mode.goalShares[mode.goalShares.size() - 2]) {
        const long long points = RoundedPercent(*latest) - RoundedPercent(*mode.goalShares[mode.goalShares.size() - 2]);
        trend = points > 0 ? "up" : (points < 0 ? "down" : "flat");
        change = points > 0 ? QString::fromUtf8("▲ +%1").arg(points)
                            : (points < 0 ? QString::fromUtf8("▼ −%1").arg(-points) : QString::fromUtf8("±0"));
    }

    mode.change->setText(change);
    mode.change->setProperty("trend", trend);
    Repolish(mode.change);

    QStringList series;
    for (const std::optional<double>& goalShare : mode.goalShares)
        series << GoalShareText(goalShare);

    mode.series->setText(series.join(QString::fromUtf8(" → ")));
    mode.series->setToolTip(mode.series->text());
    mode.record->setText(QString("%1 W / %2 D / %3 L").arg(mode.wins).arg(mode.draws).arg(mode.losses));
}

void TransferDashboardCards::UpdateMatchesTitle() {
    if (!m_nextEvaluation) {
        m_matchesCard->setTitle("Teacher matches");
        m_firstMatchLabel->setText("No match scheduled yet");
        return;
    }

    const QString next = FormatShortTimesteps(*m_nextEvaluation);
    m_matchesCard->setTitle(QString::fromUtf8("Teacher matches · next at %1").arg(next));
    m_firstMatchLabel->setText("First match at " + next);
}

void TransferDashboardCards::UpdateRowVisibility() {
    for (const Row& row : m_rows) {
        const bool fisher = QString(row.spec->key).startsWith(FISHER_PREFIX);
        const bool visible = m_visible && (!fisher || m_fisherReported);
        row.name->setVisible(visible);
        row.value->setVisible(visible);
    }
}
