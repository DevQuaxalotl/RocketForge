#pragma once

#include <functional>
#include <string>

class QWidget;

namespace ForgeGUI {
    enum class SaveConversionResult {
        /** The agent has no saves, or they're already in this build's format. */
        NotNeeded,

        Converted,

        /** The saves are still in another format; the user chose that or has been told why. */
        Unusable,
    };

    /** Whether the agent's Models folder holds saves from an older RocketForge, which this build can't use as they are. */
    bool HasOldSaves(const std::string& agentName);

    /**
     * Offers to convert the agent's saves when an older RocketForge wrote them, and converts them if the user agrees.
     * beforeConversion runs once the user agrees, before any build is locked.
     * The conversion runs on its own thread behind a modal dialog, with the model catalog paused.
     * Saves from a newer RocketForge can't be converted, so for those it only shows the reason.
     */
    SaveConversionResult OfferSaveConversion(
        QWidget* parent,
        const std::string& agentName,
        const std::function<void()>& beforeConversion = {}
    );
}
