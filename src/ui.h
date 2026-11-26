#pragma once

#include "render_settings.h"
#include "segmentation_settings.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace segmesh
{
struct RendererUiState
{
    CameraSettings camera;
    RenderSettings rendering;
    BorderSettings borders;
    SegmentationSettings segmentation;

    bool manualSegmentMerge = false;
    std::string modelLoadError;
    std::array<char, 65> seedPresetName{};
    int selectedSeedPresetIndex = -1;
    std::string seedPresetStatus;
    bool seedPresetStatusIsError = false;
};

struct RendererUiActions
{
    int pendingModelIndex = 0;
    bool requestRandomSeed = false;
    bool requestClearSeed = false;
    bool requestAutomaticStep = false;
    bool requestAutomaticStepReset = false;
    bool requestAutomaticStepFinish = false;
    bool requestCancelMergeSelection = false;
    bool requestUndoManualMerge = false;
    bool requestResetManualMerges = false;
    bool requestSaveSeedPreset = false;
    bool requestOverwriteSeedPreset = false;
    bool requestLoadSeedPreset = false;
    bool requestEditSeedPreset = false;
    bool requestRegenerateSeedPreset = false;
};

RendererUiActions drawRendererPanel(
    const std::vector<std::filesystem::path>& modelPaths,
    int selectedModelIndex,
    const std::filesystem::path& objPath,
    const std::vector<std::string>& seedPresetNames,
    const std::string& activeSeedPresetName,
    uint32_t vertexCount,
    uint32_t triangleCount,
    uint32_t seedTriangleCount,
    int automaticStepSeedCount,
    bool hasSegmentationPreview,
    uint32_t displayedRegionCount,
    uint32_t displayedTinyRegionCount,
    int32_t selectedMergeSegment,
    uint32_t manualMergeCount,
    const char* rendererName,
    RendererUiState& uiState
);
}
