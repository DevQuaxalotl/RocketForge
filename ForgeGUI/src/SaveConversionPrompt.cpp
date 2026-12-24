#include "SaveConversionPrompt.h"

#include "Common/ModelCatalog.h"

#include <AgentModelPaths.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <SaveConverter/SaveConverter.h>
#include <Storage/TrainingBuildLock.h>

#include <QDialog>
#include <QDir>
#include <QLabel>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QStringList>
#include <QThread>
#include <QVBoxLayout>

#include <exception>
#include <filesystem>
#include <future>
#include <memory>

namespace fs = std::filesystem;

namespace {
    constexpr const char* DialogTitle = "Convert Saves";
    constexpr int ProgressDialogWidth = 420;

    QString NativePath(const fs::path& path) {
        return QDir::toNativeSeparators(QString::fromStdWString(path.wstring()));
    }

    bool AskToConvert(QWidget* parent, const QString& agentName, const fs::path& modelsFolder) {
        const QString question = agentName + "'s saves are from an older RocketForge.";
        QMessageBox message(QMessageBox::Question, DialogTitle, question, QMessageBox::NoButton, parent);
        message.setInformativeText(QString("They need a one-time conversion before you can train or use them here.\n\n"
                                           "The original of every file it changes is copied to a backup folder beside this one:\n%1\n\n"
                                           "Don't use converted saves with the older version.")
                                       .arg(NativePath(modelsFolder)));

        QPushButton* convertButton = message.addButton("Convert Saves", QMessageBox::AcceptRole);
        message.addButton("Not Now", QMessageBox::RejectRole);
        message.setDefaultButton(convertButton);
        message.exec();

        return message.clickedButton() == convertButton;
    }

    /** Converts modelsFolder on a worker thread behind a modal dialog. Throws what the conversion threw. */
    RocketForge::SaveConversionReport ConvertBehindDialog(QWidget* parent, const QString& agentName, const fs::path& modelsFolder) {
        const ModelCatalog::Pause catalogPause(ModelCatalog::Instance());

        std::packaged_task<RocketForge::SaveConversionReport()> conversion([modelsFolder] {
            const std::vector<std::unique_ptr<RocketForgeTraining::TrainingBuildLock>> locks =
                RocketForgeTraining::LockAllBuilds(modelsFolder);
            return RocketForge::ConvertSaves(modelsFolder);
        });
        std::future<RocketForge::SaveConversionReport> report = conversion.get_future();

        QDialog dialog(parent);
        dialog.setWindowTitle(DialogTitle);
        dialog.setWindowFlag(Qt::WindowCloseButtonHint, false);
        dialog.setMinimumWidth(ProgressDialogWidth);

        auto* layout = new QVBoxLayout(&dialog);
        layout->addWidget(new QLabel("Converting " + agentName + "'s saves...", &dialog));

        // An empty range shows that the conversion is busy; it can't tell how far along it is.
        auto* progress = new QProgressBar(&dialog);
        progress->setRange(0, 0);
        progress->setTextVisible(false);
        layout->addWidget(progress);

        const std::unique_ptr<QThread> thread(QThread::create([&conversion] { conversion(); }));
        QObject::connect(thread.get(), &QThread::finished, &dialog, &QDialog::accept);
        thread->start();

        // Escape closes the dialog, but a conversion can't stop halfway, so it reopens until the work is done.
        while (!thread->isFinished())
            dialog.exec();
        thread->wait();

        return report.get();
    }

    void ShowReport(QWidget* parent, const QString& agentName, const RocketForge::SaveConversionReport& report) {
        QStringList details;

        if (!report.changedFiles.empty())
            details << QString("Files updated: %1").arg(report.changedFiles.size());
        if (!report.movedAside.empty())
            details << QString("Saves that couldn't be kept, now only in the backup: %1").arg(report.movedAside.size());
        if (!report.backupFolder.empty())
            details << "The originals are in:\n" + NativePath(report.backupFolder);
        for (const fs::path& folder : report.earlierBackupFolders)
            details << "An earlier conversion that didn't finish left more originals in:\n" + NativePath(folder);

        QMessageBox message(QMessageBox::Information, DialogTitle, "Converted " + agentName + "'s saves.", QMessageBox::Ok, parent);
        message.setInformativeText(details.join("\n\n"));

        if (!report.movedAside.empty()) {
            QStringList moved;
            for (const std::string& save : report.movedAside)
                moved << QString::fromStdString(save);
            message.setDetailedText("Moved into the backup:\n" + moved.join("\n"));
        }

        message.exec();
    }
}

namespace ForgeGUI {
    bool HasOldSaves(const std::string& agentName) {
        try {
            RocketForge::RequireCurrentSaveFormat(RocketForgeTraining::ResolveAgentModelsFolder(agentName));
        } catch (const RocketForge::OldSaveFormatError&) {
            return true;
        } catch (const std::exception&) {
            // Saves this build can't read at all are reported by OfferSaveConversion.
            return false;
        }

        return false;
    }

    SaveConversionResult OfferSaveConversion(QWidget* parent, const std::string& agentName, const std::function<void()>& beforeConversion) {
        const QString agent = QString::fromStdString(agentName);

        try {
            const fs::path modelsFolder = fs::absolute(RocketForgeTraining::ResolveAgentModelsFolder(agentName));

            if (!HasOldSaves(agentName)) {
                RocketForge::RequireCurrentSaveFormat(modelsFolder);
                return SaveConversionResult::NotNeeded;
            }

            if (!AskToConvert(parent, agent, modelsFolder))
                return SaveConversionResult::Unusable;

            if (beforeConversion)
                beforeConversion();

            RocketForge::SaveConversionReport report;

            try {
                report = ConvertBehindDialog(parent, agent, modelsFolder);
            } catch (const std::exception& error) {
                const QString summary = agent + "'s saves weren't converted.";
                QMessageBox message(QMessageBox::Warning, DialogTitle, summary, QMessageBox::Ok, parent);
                message.setInformativeText(QString("Error: %1\n\n"
                                                   "Once that's fixed, you can convert them again. "
                                                   "The originals of any files it had changed are in the Models.backup folders beside:\n%2")
                                               .arg(QString::fromUtf8(error.what()), NativePath(modelsFolder)));
                message.exec();

                return SaveConversionResult::Unusable;
            }

            // Another program can convert the folder while the question is open.
            if (!report.AlreadyCurrent())
                ShowReport(parent, agent, report);

            return SaveConversionResult::Converted;
        } catch (const std::exception& error) {
            QMessageBox::warning(parent, "Saves can't be used", QString::fromUtf8(error.what()));
            return SaveConversionResult::Unusable;
        }
    }
}
