#pragma once

#include <RocketForgeInference/Networks/ModelNames.h>

#include <filesystem>
#include <fstream>

namespace RocketForgeTests {

    /** Creates folder holding the running-stats file, so checkpoint scans count it as a checkpoint. */
    inline void MakeCheckpointFolder(const std::filesystem::path& folder) {
        std::filesystem::create_directories(folder);
        std::ofstream(folder / RocketForge::RUNNING_STATS_FILE_NAME) << "{}";
    }
}
