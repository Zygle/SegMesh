#include "seed_presets.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
namespace fs = std::filesystem;

constexpr uint64_t kHashOffset = 14695981039346656037ull;
constexpr uint64_t kHashPrime = 1099511628211ull;

void hashWord(uint64_t& hash, uint32_t value)
{
    for (uint32_t byte = 0; byte < 4; ++byte)
    {
        hash ^= (value >> (byte * 8)) & 0xffu;
        hash *= kHashPrime;
    }
}

std::string meshSignature(const segmesh::CpuMesh& mesh)
{
    uint64_t hash = kHashOffset;
    hashWord(hash, static_cast<uint32_t>(mesh.canonicalPositions.size()));
    hashWord(hash, static_cast<uint32_t>(mesh.faceTopologyVertexIndices.size()));
    for (const segmesh::Float3& point : mesh.canonicalPositions)
    {
        hashWord(hash, std::bit_cast<uint32_t>(point.x));
        hashWord(hash, std::bit_cast<uint32_t>(point.y));
        hashWord(hash, std::bit_cast<uint32_t>(point.z));
    }
    for (const auto& face : mesh.faceTopologyVertexIndices)
    {
        for (uint32_t vertex : face)
        {
            hashWord(hash, vertex);
        }
    }
    std::ostringstream text;
    text << std::hex << std::setw(16) << std::setfill('0') << hash;
    return text.str();
}

bool validName(std::string_view name)
{
    if (name.empty() || name.size() > 64 || name.front() == ' ' || name.back() == ' ')
    {
        return false;
    }
    for (unsigned char character : name)
    {
        const bool letter = (character >= 'a' && character <= 'z')
            || (character >= 'A' && character <= 'Z');
        const bool digit = character >= '0' && character <= '9';
        if (!letter && !digit && character != '_' && character != '-' && character != ' ')
        {
            return false;
        }
    }
    return true;
}

std::string lowerAscii(std::string_view name)
{
    std::string lowered(name);
    for (char& character : lowered)
    {
        if (character >= 'A' && character <= 'Z')
        {
            character = static_cast<char>(character - 'A' + 'a');
        }
    }
    return lowered;
}

bool readUnsigned(std::istream& input, uint32_t& outValue)
{
    std::string token;
    if (!(input >> token))
    {
        return false;
    }
    const char* first = token.data();
    const char* last = first + token.size();
    const auto result = std::from_chars(first, last, outValue);
    return result.ec == std::errc{} && result.ptr == last;
}

fs::path filePath(const fs::path& directory, std::string_view name)
{
    return directory / (std::string(name) + ".seeds");
}
}

namespace segmesh
{
bool SeedPresetStore::initialize(const CpuMesh& mesh, const fs::path& rootDirectory, std::string& error)
{
    error.clear();
    directory_.clear();
    signature_.clear();
    faceCount_ = 0;
    const std::size_t faceCount = mesh.indices.size() / 3;
    if (rootDirectory.empty() || mesh.indices.size() % 3 != 0 || faceCount == 0
        || faceCount > std::numeric_limits<uint32_t>::max()
        || mesh.faceTopologyVertexIndices.size() != faceCount
        || mesh.canonicalPositions.empty()
        || mesh.canonicalPositions.size() > std::numeric_limits<uint32_t>::max())
    {
        error = "The mesh cannot be used for seed presets.";
        return false;
    }
    for (const Float3& point : mesh.canonicalPositions)
    {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        {
            error = "The mesh contains a non-finite vertex position.";
            return false;
        }
    }
    for (const auto& face : mesh.faceTopologyVertexIndices)
    {
        for (uint32_t vertex : face)
        {
            if (vertex >= mesh.canonicalPositions.size())
            {
                error = "The mesh contains an out-of-range topology vertex.";
                return false;
            }
        }
    }

    signature_ = meshSignature(mesh);
    faceCount_ = static_cast<uint32_t>(faceCount);
    directory_ = rootDirectory / signature_;
    return true;
}

bool SeedPresetStore::list(std::vector<std::string>& outNames, std::string& error) const
{
    error.clear();
    if (directory_.empty())
    {
        error = "Seed preset storage has not been initialized.";
        return false;
    }

    std::vector<std::string> names;
    std::error_code ioError;
    const bool exists = fs::exists(directory_, ioError);
    if (ioError)
    {
        error = "Cannot access seed preset directory: " + ioError.message();
        return false;
    }
    if (exists)
    {
        for (fs::directory_iterator it(directory_, ioError), end; it != end && !ioError; it.increment(ioError))
        {
            if (!it->is_regular_file(ioError))
            {
                if (ioError)
                {
                    break;
                }
                continue;
            }
            const fs::path path = it->path();
            if (path.extension() == ".seeds")
            {
                const std::string name = path.stem().string();
                if (validName(name))
                {
                    names.push_back(name);
                }
            }
        }
        if (ioError)
        {
            error = "Cannot list seed presets: " + ioError.message();
            return false;
        }
    }
    std::sort(names.begin(), names.end(), [](const std::string& first, const std::string& second)
    {
        return lowerAscii(first) < lowerAscii(second);
    });
    outNames = std::move(names);
    return true;
}

bool SeedPresetStore::save(
    std::string_view name,
    std::span<const uint32_t> seedTriangles,
    bool overwrite,
    std::string& error
) const
{
    error.clear();
    if (directory_.empty())
    {
        error = "Seed preset storage has not been initialized.";
        return false;
    }
    if (!validName(name))
    {
        error = "Preset names must use 1-64 letters, numbers, spaces, underscores, or hyphens, with no edge spaces.";
        return false;
    }
    if (seedTriangles.empty() || seedTriangles.size() > faceCount_)
    {
        error = "Save requires at least one seed and no more seeds than triangles.";
        return false;
    }
    std::vector<bool> seen(faceCount_, false);
    for (uint32_t face : seedTriangles)
    {
        if (face >= faceCount_ || seen[face])
        {
            error = "Seed preset contains a duplicate or out-of-range triangle.";
            return false;
        }
        seen[face] = true;
    }

    std::vector<std::string> names;
    if (!list(names, error))
    {
        return false;
    }
    const std::string foldedName = lowerAscii(name);
    bool exactNameExists = false;
    for (const std::string& candidate : names)
    {
        if (lowerAscii(candidate) != foldedName)
        {
            continue;
        }
        if (!overwrite || candidate != name)
        {
            error = "A preset with this name already exists. Use Overwrite selected or choose another name.";
            return false;
        }
        exactNameExists = true;
    }
    if (overwrite && !exactNameExists)
    {
        error = "Select an existing preset with the same name to overwrite it.";
        return false;
    }

    std::error_code ioError;
    fs::create_directories(directory_, ioError);
    if (ioError)
    {
        error = "Cannot create seed preset directory: " + ioError.message();
        return false;
    }
    const fs::path target = filePath(directory_, name);
    const fs::path temporary = target.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output)
        {
            error = "Cannot open temporary seed preset file for writing.";
            return false;
        }
        output << "SEGMESH_SEEDS 1\n";
        output << "mesh " << signature_ << '\n';
        output << "faces " << faceCount_ << '\n';
        output << "count " << seedTriangles.size() << '\n';
        for (uint32_t face : seedTriangles)
        {
            output << "seed " << face << '\n';
        }
        output.close();
        if (!output)
        {
            fs::remove(temporary, ioError);
            error = "Cannot finish writing seed preset file.";
            return false;
        }
    }
    fs::rename(temporary, target, ioError);
    if (ioError)
    {
        std::error_code cleanupError;
        fs::remove(temporary, cleanupError);
        error = "Cannot save seed preset: " + ioError.message();
        return false;
    }
    return true;
}

bool SeedPresetStore::load(std::string_view name, std::vector<uint32_t>& outSeedTriangles, std::string& error) const
{
    error.clear();
    if (directory_.empty() || !validName(name))
    {
        error = "Select a valid seed preset for the current model.";
        return false;
    }
    std::ifstream input(filePath(directory_, name));
    if (!input)
    {
        error = "Cannot open the selected seed preset.";
        return false;
    }

    std::string label;
    std::string value;
    if (!(input >> label >> value) || label != "SEGMESH_SEEDS" || value != "1"
        || !(input >> label >> value) || label != "mesh" || value != signature_)
    {
        error = "Seed preset version or mesh signature does not match the current model.";
        return false;
    }
    uint32_t storedFaceCount = 0;
    uint32_t seedCount = 0;
    if (!(input >> label) || label != "faces" || !readUnsigned(input, storedFaceCount)
        || storedFaceCount != faceCount_
        || !(input >> label) || label != "count" || !readUnsigned(input, seedCount)
        || seedCount == 0 || seedCount > faceCount_)
    {
        error = "Seed preset face or seed count is invalid.";
        return false;
    }
    std::vector<uint32_t> loaded;
    loaded.reserve(seedCount);
    std::vector<bool> seen(faceCount_, false);
    for (uint32_t index = 0; index < seedCount; ++index)
    {
        uint32_t face = 0;
        if (!(input >> label) || label != "seed" || !readUnsigned(input, face)
            || face >= faceCount_ || seen[face])
        {
            error = "Seed preset contains a missing, duplicate, or out-of-range triangle.";
            return false;
        }
        seen[face] = true;
        loaded.push_back(face);
    }
    input >> std::ws;
    if (input.peek() != std::char_traits<char>::eof() || input.bad())
    {
        error = "Seed preset contains unexpected data after its seed list.";
        return false;
    }
    outSeedTriangles = std::move(loaded);
    return true;
}
}
