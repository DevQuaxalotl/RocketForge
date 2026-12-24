#pragma once

#include <QList>
#include <QMap>
#include <QString>
#include <QStringList>

#include <optional>
#include <vector>

class QGridLayout;
class QGroupBox;
class QLabel;
class QVBoxLayout;
class QWidget;

/**
 * The Training tab's cards for a transfer run: Teacher matches, Imitation and Transfer progress,
 * plus the transfer rows it adds to the Collect and Timing cards.
 * It shows the transfer keys of each printed report; MainWindow places the cards and swaps them with the PPO cards.
 */
class TransferDashboardCards {
public:
    /** Creates the three cards under parent, hidden, and appends the transfer rows to the Collect and Timing grids. */
    TransferDashboardCards(QWidget* parent, QGridLayout* collectGrid, QGridLayout* timingGrid);

    /** Shows the cards and the Collect and Timing rows for a transfer run, and hides them for any other run. */
    void SetVisible(bool transferRun);

    bool IsVisible() const { return m_visible; }

    QGroupBox* MatchesCard() const { return m_matchesCard; }

    QGroupBox* ImitationCard() const { return m_imitationCard; }

    QGroupBox* ProgressCard() const { return m_progressCard; }

    /**
     * Shows a transfer key's value, and returns false for any key the cards don't show.
     * The Fisher keys also appear in PPO reports, so they count only while the cards are visible.
     * Match results take effect when the report finishes.
     */
    bool HandleMetric(const QString& key, const QString& rawValue);

    /** Starts a printed report, whose rows FinishReport then checks. */
    void BeginReport();

    /**
     * Rows the report left out show "—", except the match results and the evaluation time, which arrive only on evaluation iterations.
     * Each mode whose games arrived in this report adds one evaluation to its history.
     */
    void FinishReport();

    /** Clears every value and the match history, and hides the Fisher rows until a Fisher value arrives again. */
    void Reset();

    /**
     * The seconds the evaluations before the target will take: the smoothed evaluation time times the evaluations left.
     * 0 until an evaluation has been timed and two different next-evaluation points have shown the interval.
     */
    double RemainingEvaluationSeconds(quint64 remainingTimesteps) const;

    /** Every report key the cards read, except the per-mode match keys. */
    static QStringList ReadKeys();

private:
    friend class TrainingDashboardTests;

    enum class Format { Number, Percent, Timesteps, StudentChance };
    enum class Place { Imitation, Progress, Collect, Timing };

    struct RowSpec {
        const char* key;
        const char* name;
        Format format;
        Place place;
        int row;
        int column;

        /** Reported only on evaluation iterations, so the row keeps its value between them. */
        bool evaluationOnly;
    };

    struct Row {
        const RowSpec* spec = nullptr;
        QLabel* name = nullptr;
        QLabel* value = nullptr;
        bool reportedThisReport = false;
    };

    /** One evaluated mode, such as 1v1: its goal-share history and the labels that show it. */
    struct MatchMode {
        /** Goal shares of this session's evaluations, oldest first; nullopt for an evaluation whose every game was a draw. */
        QList<std::optional<double>> goalShares;
        int wins = 0;
        int draws = 0;
        int losses = 0;

        QWidget* container = nullptr;
        QLabel* goalShare = nullptr;
        QLabel* change = nullptr;
        QLabel* record = nullptr;
        QLabel* series = nullptr;
    };

    /** The match keys of the report being received, per mode. */
    struct PendingEvaluation {
        bool gamesArrived = false;
        int wins = 0;
        int draws = 0;
        int losses = 0;
        std::optional<double> goalShare;
    };

    static const std::vector<RowSpec>& RowSpecs();
    static QString FormatValue(Format format, const QString& key, const QString& rawValue);
    bool HandleMatchMetric(const QString& key, const QString& rawValue);
    void AddEvaluation(const QString& mode, const PendingEvaluation& evaluation);

    /** The mode's entry, with its card widgets created on first use. */
    MatchMode& ModeWidgets(const QString& mode);

    static void ShowMatchMode(MatchMode& mode);
    void UpdateMatchesTitle();
    void UpdateRowVisibility();

    QGroupBox* m_matchesCard = nullptr;
    QGroupBox* m_imitationCard = nullptr;
    QGroupBox* m_progressCard = nullptr;
    QVBoxLayout* m_matchesLayout = nullptr;
    QLabel* m_firstMatchLabel = nullptr;

    std::vector<Row> m_rows;
    QMap<QString, MatchMode> m_modes;
    QMap<QString, PendingEvaluation> m_pendingEvaluations;

    bool m_visible = false;

    /** Set once a Fisher value arrives in this stage; a run with the penalty off never shows the Fisher rows. */
    bool m_fisherReported = false;

    std::optional<quint64> m_transferTimesteps;
    std::optional<quint64> m_nextEvaluation;
    quint64 m_evaluationInterval = 0;
    double m_smoothedEvaluationSeconds = 0.0;
};
