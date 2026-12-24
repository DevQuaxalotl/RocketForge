# Windows limits a path to 260 characters unless the system enables long paths
# (LongPathsEnabled under HKLM\SYSTEM\CurrentControlSet\Control\FileSystem) and the executable's manifest opts in.
# Exported packages, fingerprint caches and test folders can nest deeper than that limit.
set(ROCKETFORGE_LONG_PATH_MANIFEST "${CMAKE_CURRENT_LIST_DIR}/LongPathAware.manifest")

# Embeds the manifest that opts `target` into long paths; does nothing outside MSVC.
function(rocketforge_long_path_aware target)
	if(MSVC)
		target_sources(${target} PRIVATE "${ROCKETFORGE_LONG_PATH_MANIFEST}")
	endif()
endfunction()
