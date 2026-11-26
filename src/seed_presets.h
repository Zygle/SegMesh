#pragma once

#include "mesh_types.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace segmesh
{
class SeedPresetStore
{
public:
    bool initialize(const CpuMesh& mesh, const std::filesystem::path& rootDirectory, std::string& error);
    bool list(std::vector<std::string>& outNames, std::string& error) const;
    bool save(std::string_view name, std::span<const uint32_t> seedTriangles, bool overwrite, std::string& error) const;
    bool load(std::string_view name, std::vector<uint32_t>& outSeedTriangles, std::string& error) const;

private:
    std::filesystem::path directory_;
    std::string signature_;
    uint32_t faceCount_ = 0;
};
}
