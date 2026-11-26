#include "renderer.h"
#include "camera.h"
#include "obj_loader.h"

#include <bgfx/platform.h>
#include <GLFW/glfw3native.h>
#include <bx/math.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace
{
bgfx::VertexLayout g_meshVertexLayout;

void initializeMeshVertexLayout()
{
    g_meshVertexLayout.begin()
        .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
        .add(bgfx::Attrib::Normal, 4, bgfx::AttribType::Uint8, true, false)
        .add(bgfx::Attrib::TexCoord0, 4, bgfx::AttribType::Uint8, true, false)
        .end();
}

std::optional<std::vector<uint8_t> > readBinaryFile(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
    {
        return std::nullopt;
    }

    const std::streamsize size = input.tellg();
    if (size <= 0)
    {
        return std::nullopt;
    }

    std::vector<uint8_t> bytes(static_cast<std::size_t>(size));
    input.seekg(0, std::ios::beg);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), size))
    {
        return std::nullopt;
    }

    return bytes;
}

bgfx::ShaderHandle loadShaderFromFile(const std::filesystem::path& path)
{
    const auto bytes = readBinaryFile(path);
    if (!bytes.has_value())
    {
        return BGFX_INVALID_HANDLE;
    }

    const bgfx::Memory* memory = bgfx::copy(bytes->data(), static_cast<uint32_t>(bytes->size()));
    bgfx::ShaderHandle shader = bgfx::createShader(memory);
    if (bgfx::isValid(shader))
    {
        const std::string name = path.filename().string();
        bgfx::setName(shader, name.c_str());
    }

    return shader;
}

segmesh::Float3 normalize(const segmesh::Float3& v, const segmesh::Float3& fallback)
{
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq < 1.0e-12f)
    {
        return fallback;
    }

    const float invLen = 1.0f / std::sqrt(lenSq);
    return {v.x * invLen, v.y * invLen, v.z * invLen};
}

void destroyUniform(bgfx::UniformHandle& uniform)
{
    if (bgfx::isValid(uniform))
    {
        bgfx::destroy(uniform);
    }

    uniform = BGFX_INVALID_HANDLE;
}

void destroyGpuMeshHandles(segmesh::GpuMesh& gpuMesh)
{
    if (bgfx::isValid(gpuMesh.vbh))
    {
        bgfx::destroy(gpuMesh.vbh);
    }

    if (bgfx::isValid(gpuMesh.ibh))
    {
        bgfx::destroy(gpuMesh.ibh);
    }

    gpuMesh.vbh = BGFX_INVALID_HANDLE;
    gpuMesh.ibh = BGFX_INVALID_HANDLE;
    gpuMesh.indexCount = 0;
}

void destroyIndexBuffer(bgfx::IndexBufferHandle& handle)
{
    if (bgfx::isValid(handle))
    {
        bgfx::destroy(handle);
    }

    handle = BGFX_INVALID_HANDLE;
}

bool uploadLineMesh(
    const std::vector<segmesh::Float3>& positions,
    const std::vector<uint32_t>& indices,
    const char* description,
    segmesh::GpuMesh& outMesh,
    std::string& error
)
{
    outMesh = {};
    if (indices.empty())
    {
        return true;
    }

    if (positions.empty())
    {
        error = std::string(description) + " has indices but no vertices.";
        return false;
    }

    if ((indices.size() % 2) != 0)
    {
        error = std::string(description) + " index count must describe a line list.";
        return false;
    }

    if (positions.size() > std::numeric_limits<uint32_t>::max()
        || positions.size() > std::numeric_limits<uint32_t>::max() / sizeof(segmesh::MeshVertex)
        || indices.size() > std::numeric_limits<uint32_t>::max() / sizeof(uint32_t))
    {
        error = std::string(description) + " is too large for a bgfx buffer.";
        return false;
    }

    for (const uint32_t index : indices)
    {
        if (index >= positions.size())
        {
            error = std::string(description) + " contains an out-of-range vertex index.";
            return false;
        }
    }

    constexpr uint32_t kNeutralLineNormal = 0xffff8080u;
    std::vector<segmesh::MeshVertex> vertices;
    vertices.reserve(positions.size());
    for (const segmesh::Float3& position : positions)
    {
        if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z))
        {
            error = std::string(description) + " contains a non-finite vertex position.";
            return false;
        }

        vertices.push_back({position.x, position.y, position.z, kNeutralLineNormal, 0xffffffffu});
    }

    const bgfx::Memory* vmem = bgfx::copy(
        vertices.data(),
        static_cast<uint32_t>(vertices.size() * sizeof(segmesh::MeshVertex))
    );
    outMesh.vbh = bgfx::createVertexBuffer(vmem, g_meshVertexLayout);

    const bgfx::Memory* imem = bgfx::copy(
        indices.data(),
        static_cast<uint32_t>(indices.size() * sizeof(uint32_t))
    );
    outMesh.ibh = bgfx::createIndexBuffer(imem, BGFX_BUFFER_INDEX32);
    outMesh.indexCount = static_cast<uint32_t>(indices.size());

    if (!bgfx::isValid(outMesh.vbh) || !bgfx::isValid(outMesh.ibh))
    {
        error = std::string("Failed to create bgfx buffers for ") + description + ".";
        destroyGpuMeshHandles(outMesh);
        return false;
    }

    return true;
}

segmesh::Float3 colorForGroup(uint32_t groupIndex)
{
    static constexpr std::array<segmesh::Float3, 32> kGroupPalette = {{
        {0.90f, 0.32f, 0.32f},
        {0.24f, 0.62f, 0.90f},
        {0.34f, 0.76f, 0.42f},
        {0.94f, 0.72f, 0.24f},
        {0.62f, 0.42f, 0.86f},
        {0.24f, 0.72f, 0.78f},
        {0.87f, 0.42f, 0.68f},
        {0.54f, 0.70f, 0.25f},
        {0.95f, 0.48f, 0.22f},
        {0.42f, 0.50f, 0.92f},
        {0.28f, 0.80f, 0.62f},
        {0.82f, 0.36f, 0.88f},
        {0.74f, 0.78f, 0.26f},
        {0.20f, 0.54f, 0.70f},
        {0.96f, 0.58f, 0.55f},
        {0.42f, 0.84f, 0.30f},
        {0.76f, 0.46f, 0.28f},
        {0.52f, 0.38f, 0.68f},
        {0.28f, 0.68f, 0.50f},
        {0.92f, 0.82f, 0.40f},
        {0.30f, 0.42f, 0.74f},
        {0.82f, 0.30f, 0.46f},
        {0.40f, 0.76f, 0.88f},
        {0.64f, 0.58f, 0.24f},
        {0.98f, 0.38f, 0.28f},
        {0.48f, 0.64f, 0.34f},
        {0.72f, 0.36f, 0.64f},
        {0.26f, 0.76f, 0.70f},
        {0.70f, 0.54f, 0.88f},
        {0.88f, 0.64f, 0.34f},
        {0.34f, 0.58f, 0.40f},
        {0.78f, 0.28f, 0.72f},
    }};

    return kGroupPalette[static_cast<std::size_t>(groupIndex % kGroupPalette.size())];
}

std::vector<uint32_t> buildSegmentBorderIndices(
    const segmesh::CpuMesh& mesh,
    const std::vector<uint32_t>& triangleGroups
)
{
    const uint32_t triangleCount = static_cast<uint32_t>(mesh.indices.size() / 3);
    std::vector<uint32_t> segmentBorderIndices;
    segmentBorderIndices.reserve(triangleCount * 2);

    if (mesh.faceAdjacency.size() != triangleCount || mesh.faceRenderEdges.size() != triangleCount)
    {
        return segmentBorderIndices;
    }

    for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
    {
        const uint32_t groupIndex = triangleGroups[static_cast<std::size_t>(triangleIndex)];

        const segmesh::FaceAdjacency& adjacency = mesh.faceAdjacency[static_cast<std::size_t>(triangleIndex)];
        const segmesh::FaceRenderEdges& renderEdges = mesh.faceRenderEdges[static_cast<std::size_t>(triangleIndex)];
        for (std::size_t edgeSlot = 0; edgeSlot < adjacency.neighbors.size(); ++edgeSlot)
        {
            const int32_t neighborIndex = adjacency.neighbors[edgeSlot];
            if (neighborIndex < 0 || triangleIndex >= static_cast<uint32_t>(neighborIndex))
            {
                continue;
            }

            const uint32_t neighborGroupIndex = triangleGroups[static_cast<std::size_t>(neighborIndex)];
            if (groupIndex != neighborGroupIndex)
            {
                segmentBorderIndices.push_back(renderEdges.indices[edgeSlot][0]);
                segmentBorderIndices.push_back(renderEdges.indices[edgeSlot][1]);
            }
        }
    }

    return segmentBorderIndices;
}
}

namespace segmesh
{
Renderer::~Renderer()
{
    shutdown();
}

bool Renderer::initialize(GLFWwindow* window, uint32_t width, uint32_t height, std::string& error)
{
    shutdown();

    if (window == nullptr)
    {
        error = "Renderer initialization received null window.";
        return false;
    }

    bgfx::PlatformData platformData{};
    platformData.context = nullptr;
    platformData.backBuffer = nullptr;
    platformData.backBufferDS = nullptr;
    bool detectedNativeBackend = false;

#if defined(GLFW_EXPOSE_NATIVE_WAYLAND)
    if (!detectedNativeBackend)
    {
        wl_display* display = glfwGetWaylandDisplay();
        wl_surface* surface = glfwGetWaylandWindow(window);
        if (display != nullptr && surface != nullptr)
        {
            platformData.ndt = display;
            platformData.nwh = surface;
            platformData.type = bgfx::NativeWindowHandleType::Wayland;
            detectedNativeBackend = true;
        }
    }
#endif

#if defined(GLFW_EXPOSE_NATIVE_X11)
    if (!detectedNativeBackend)
    {
        Display* display = glfwGetX11Display();
        const Window x11Window = glfwGetX11Window(window);
        if (display != nullptr && x11Window != 0)
        {
            platformData.ndt = display;
            platformData.nwh = reinterpret_cast<void*>(static_cast<uintptr_t>(x11Window));
            // bgfx treats X11 as the Linux default native handle type.
            platformData.type = bgfx::NativeWindowHandleType::Default;
            detectedNativeBackend = true;
        }
    }
#endif

    if (!detectedNativeBackend)
    {
        error = "Unable to detect a supported native window backend. Build with Wayland and/or X11 support.";
        return false;
    }

    bgfx::renderFrame();

    bgfx::Init init{};
    init.type = bgfx::RendererType::Vulkan;
    init.platformData = platformData;
    init.resolution.width = width;
    init.resolution.height = height;
    init.resolution.reset = BGFX_RESET_VSYNC;

    if (!bgfx::init(init))
    {
        error = "bgfx::init failed";
        return false;
    }
    initialized_ = true;

    const auto shaderDir = findFirstExisting({
        "build/shaders/spirv",
        "shaders/spirv",
        "../build/shaders/spirv",
        "../../build/shaders/spirv",
    });
    if (!shaderDir.has_value())
    {
        error = "Unable to find bgfx runtime shader directory.";
        shutdown();
        return false;
    }

    bgfx::ShaderHandle vsh = loadShaderFromFile(*shaderDir / "vs_triangle.bin");
    bgfx::ShaderHandle fsh = loadShaderFromFile(*shaderDir / "fs_triangle.bin");
    if (!bgfx::isValid(vsh) || !bgfx::isValid(fsh))
    {
        if (bgfx::isValid(vsh))
        {
            bgfx::destroy(vsh);
        }
        if (bgfx::isValid(fsh))
        {
            bgfx::destroy(fsh);
        }
        error = "Failed to load shader binaries from: " + shaderDir->string();
        shutdown();
        return false;
    }

    meshProgram_ = bgfx::createProgram(vsh, fsh, true);
    if (!bgfx::isValid(meshProgram_))
    {
        error = "Failed to create mesh program.";
        shutdown();
        return false;
    }

    initializeMeshVertexLayout();

    uBaseColor_ = bgfx::createUniform("u_baseColor", bgfx::UniformType::Vec4);
    uLightDir_ = bgfx::createUniform("u_lightDir", bgfx::UniformType::Vec4);
    uLightColor_ = bgfx::createUniform("u_lightColor", bgfx::UniformType::Vec4);
    uCameraPos_ = bgfx::createUniform("u_cameraPos", bgfx::UniformType::Vec4);
    uMaterial_ = bgfx::createUniform("u_material", bgfx::UniformType::Vec4);
    uDrawParams_ = bgfx::createUniform("u_drawParams", bgfx::UniformType::Vec4);

    if (!bgfx::isValid(uBaseColor_) || !bgfx::isValid(uLightDir_) || !bgfx::isValid(uLightColor_)
        || !bgfx::isValid(uCameraPos_) || !bgfx::isValid(uMaterial_) || !bgfx::isValid(uDrawParams_))
    {
        error = "Failed to create one or more renderer uniforms.";
        shutdown();
        return false;
    }

    return true;
}

bool Renderer::uploadMesh(const CpuMesh& mesh, GpuMesh& outMesh, std::string& error)
{
    if (mesh.vertices.empty() || mesh.indices.empty() || mesh.indices.size() % 3 != 0)
    {
        error = "Mesh must contain vertices and complete triangles.";
        return false;
    }
    if (mesh.vertices.size() > std::numeric_limits<uint32_t>::max() / sizeof(MeshVertex)
        || mesh.indices.size() > std::numeric_limits<uint32_t>::max() / sizeof(uint32_t))
    {
        error = "Mesh exceeds the supported bgfx buffer size.";
        return false;
    }
    for (const uint32_t index : mesh.indices)
    {
        if (index >= mesh.vertices.size())
        {
            error = "Mesh contains an out-of-range vertex index.";
            return false;
        }
    }

    const bgfx::Memory* vmem = bgfx::copy(
        mesh.vertices.data(),
        static_cast<uint32_t>(mesh.vertices.size() * sizeof(MeshVertex))
    );
    outMesh.vbh = bgfx::createVertexBuffer(vmem, g_meshVertexLayout);

    const bgfx::Memory* imem = bgfx::copy(
        mesh.indices.data(),
        static_cast<uint32_t>(mesh.indices.size() * sizeof(uint32_t))
    );
    outMesh.ibh = bgfx::createIndexBuffer(imem, BGFX_BUFFER_INDEX32);
    outMesh.indexCount = static_cast<uint32_t>(mesh.indices.size());

    if (!bgfx::isValid(outMesh.vbh) || !bgfx::isValid(outMesh.ibh))
    {
        error = "Failed to create bgfx mesh buffers.";
        destroyGpuMeshHandles(outMesh);
        return false;
    }

    return true;
}

bool Renderer::loadMesh(const CpuMesh& mesh, std::string& error)
{
    if (!initialized_)
    {
        error = "Renderer is not initialized.";
        return false;
    }

    GpuMesh newMesh{};
    if (!uploadMesh(mesh, newMesh, error))
    {
        return false;
    }

    destroyGpuMesh();
    gpuMesh_ = newMesh;
    clearTriangleGroups();
    clearSeedTriangle();
    clearHighlightedSegment();
    return true;
}

bool Renderer::setSeedTriangles(
    const CpuMesh& mesh,
    std::span<const uint32_t> triangleIndices,
    std::string& error
)
{
    error.clear();
    if (!initialized_ || !bgfx::isValid(gpuMesh_.vbh) || !bgfx::isValid(gpuMesh_.ibh))
    {
        error = "Renderer mesh must be loaded before selecting a seed triangle.";
        return false;
    }

    if (triangleIndices.empty())
    {
        clearSeedTriangle();
        return true;
    }
    if (mesh.indices.size() % 3 != 0
        || triangleIndices.size() > std::numeric_limits<uint32_t>::max() / (3 * sizeof(uint32_t)))
    {
        error = "Seed triangle data exceeds the supported buffer size or contains incomplete triangles.";
        return false;
    }

    const std::size_t triangleCount = mesh.indices.size() / 3;
    std::vector<uint32_t> newSeedTriangleIndices;
    newSeedTriangleIndices.reserve(triangleIndices.size() * 3);
    for (const uint32_t triangleIndex : triangleIndices)
    {
        if (triangleIndex >= triangleCount)
        {
            error = "Seed triangle index is out of range.";
            return false;
        }
        const std::size_t offset = static_cast<std::size_t>(triangleIndex) * 3;
        for (std::size_t corner = 0; corner < 3; ++corner)
        {
            const uint32_t index = mesh.indices[offset + corner];
            if (index >= mesh.vertices.size())
            {
                error = "Seed triangle contains an out-of-range vertex index.";
                return false;
            }
            newSeedTriangleIndices.push_back(index);
        }
    }

    const bgfx::Memory* imem = bgfx::copy(
        newSeedTriangleIndices.data(),
        static_cast<uint32_t>(newSeedTriangleIndices.size() * sizeof(uint32_t))
    );
    const bgfx::IndexBufferHandle ibh = bgfx::createIndexBuffer(imem, BGFX_BUFFER_INDEX32);
    if (!bgfx::isValid(ibh))
    {
        error = "Failed to create seed triangle index buffer.";
        return false;
    }

    if (bgfx::isValid(seedTriangleIbh_))
    {
        bgfx::destroy(seedTriangleIbh_);
    }
    seedTriangleIbh_ = ibh;
    seedTriangleIndices_ = std::move(newSeedTriangleIndices);
    return true;
}

bool Renderer::setTriangleGroups(
    const CpuMesh& mesh,
    const std::vector<uint32_t>& triangleGroups,
    const std::vector<float>& triangleConfidence,
    uint32_t groupCount,
    std::string& error
)
{
    if (!initialized_ || !bgfx::isValid(gpuMesh_.vbh) || !bgfx::isValid(gpuMesh_.ibh))
    {
        error = "Renderer mesh must be loaded before assigning triangle groups.";
        return false;
    }

    const uint32_t triangleCount = static_cast<uint32_t>(mesh.indices.size() / 3);
    if (groupCount == 0)
    {
        error = "Triangle group count must be greater than zero.";
        return false;
    }

    if (triangleGroups.size() != triangleCount)
    {
        error = "Triangle group assignment size does not match the triangle count.";
        return false;
    }
    if (triangleConfidence.size() != triangleCount)
    {
        error = "Triangle confidence count does not match the triangle count.";
        return false;
    }
    if (mesh.vertices.size() > std::numeric_limits<uint32_t>::max() / sizeof(MeshVertex))
    {
        error = "Mesh vertex buffer is too large.";
        return false;
    }

    std::vector<MeshVertex> shadedVertices = mesh.vertices;
    for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
    {
        const float confidence = triangleConfidence[static_cast<std::size_t>(triangleIndex)];
        if (!std::isfinite(confidence) || confidence < 0.0f || confidence > 1.0f)
        {
            error = "Triangle confidence must be finite and between zero and one.";
            return false;
        }
        const uint32_t byte = static_cast<uint32_t>(std::lround(confidence * 255.0f));
        const uint32_t packedConfidence = byte * 0x01010101u;
        for (uint32_t corner = 0; corner < 3; ++corner)
        {
            const uint32_t vertexIndex = mesh.indices[triangleIndex * 3 + corner];
            if (vertexIndex >= shadedVertices.size())
            {
                error = "Mesh contains an out-of-range vertex index.";
                return false;
            }
            shadedVertices[vertexIndex].confidence = packedConfidence;
        }
    }

    std::vector<std::vector<uint32_t> > groupedIndices(groupCount);
    for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
    {
        const uint32_t groupIndex = triangleGroups[triangleIndex];
        if (groupIndex >= groupCount)
        {
            error = "Triangle group assignment contains an out-of-range group id.";
            return false;
        }

        const uint32_t indexOffset = triangleIndex * 3;
        std::vector<uint32_t>& groupIndices = groupedIndices[groupIndex];
        groupIndices.push_back(mesh.indices[indexOffset + 0]);
        groupIndices.push_back(mesh.indices[indexOffset + 1]);
        groupIndices.push_back(mesh.indices[indexOffset + 2]);
    }

    std::vector<TriangleGroupDraw> newTriangleGroupDraws;
    newTriangleGroupDraws.reserve(groupCount);
    for (uint32_t groupIndex = 0; groupIndex < groupCount; ++groupIndex)
    {
        const std::vector<uint32_t>& groupIndices = groupedIndices[groupIndex];
        if (groupIndices.empty())
        {
            continue;
        }

        const bgfx::Memory* imem = bgfx::copy(
            groupIndices.data(),
            static_cast<uint32_t>(groupIndices.size() * sizeof(uint32_t))
        );
        TriangleGroupDraw groupDraw{};
        groupDraw.ibh = bgfx::createIndexBuffer(imem, BGFX_BUFFER_INDEX32);
        groupDraw.indexCount = static_cast<uint32_t>(groupIndices.size());
        groupDraw.color = colorForGroup(groupIndex);
        if (!bgfx::isValid(groupDraw.ibh))
        {
            error = "Failed to create one of the triangle group index buffers.";
            for (TriangleGroupDraw& createdGroupDraw : newTriangleGroupDraws)
            {
                destroyIndexBuffer(createdGroupDraw.ibh);
            }
            return false;
        }

        newTriangleGroupDraws.push_back(groupDraw);
    }

    const std::vector<uint32_t> segmentBorderIndices = buildSegmentBorderIndices(mesh, triangleGroups);

    bgfx::IndexBufferHandle newSegmentBorderIbh = BGFX_INVALID_HANDLE;
    uint32_t newSegmentBorderIndexCount = 0;
    if (!segmentBorderIndices.empty())
    {
        const bgfx::Memory* imem = bgfx::copy(
            segmentBorderIndices.data(),
            static_cast<uint32_t>(segmentBorderIndices.size() * sizeof(uint32_t))
        );
        newSegmentBorderIbh = bgfx::createIndexBuffer(imem, BGFX_BUFFER_INDEX32);
        if (!bgfx::isValid(newSegmentBorderIbh))
        {
            error = "Failed to create the segment border index buffer.";
            for (TriangleGroupDraw& createdGroupDraw : newTriangleGroupDraws)
            {
                destroyIndexBuffer(createdGroupDraw.ibh);
            }
            return false;
        }

        newSegmentBorderIndexCount = static_cast<uint32_t>(segmentBorderIndices.size());
    }

    const bgfx::Memory* vmem = bgfx::copy(
        shadedVertices.data(),
        static_cast<uint32_t>(shadedVertices.size() * sizeof(MeshVertex))
    );
    const bgfx::VertexBufferHandle newVertexBuffer = bgfx::createVertexBuffer(vmem, g_meshVertexLayout);
    if (!bgfx::isValid(newVertexBuffer))
    {
        error = "Failed to create the triangle confidence vertex buffer.";
        destroyIndexBuffer(newSegmentBorderIbh);
        for (TriangleGroupDraw& groupDraw : newTriangleGroupDraws)
        {
            destroyIndexBuffer(groupDraw.ibh);
        }
        return false;
    }

    clearTriangleGroups();
    bgfx::destroy(gpuMesh_.vbh);
    gpuMesh_.vbh = newVertexBuffer;
    segmentBorderIbh_ = newSegmentBorderIbh;
    segmentBorderIndexCount_ = newSegmentBorderIndexCount;
    triangleGroupDraws_ = std::move(newTriangleGroupDraws);
    return true;
}

bool Renderer::setHighlightedSegment(
    const CpuMesh& mesh,
    const std::vector<uint32_t>& triangleGroups,
    uint32_t groupIndex,
    std::string& error
)
{
    if (!initialized_ || !bgfx::isValid(gpuMesh_.vbh) || !bgfx::isValid(gpuMesh_.ibh))
    {
        error = "Renderer mesh must be loaded before highlighting a segment.";
        return false;
    }

    const uint32_t triangleCount = static_cast<uint32_t>(mesh.indices.size() / 3);
    if (triangleGroups.size() != triangleCount)
    {
        error = "Triangle group assignment size does not match the triangle count.";
        return false;
    }

    std::vector<uint32_t> highlightedIndices;
    for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
    {
        if (triangleGroups[static_cast<std::size_t>(triangleIndex)] != groupIndex)
        {
            continue;
        }

        const uint32_t indexOffset = triangleIndex * 3;
        highlightedIndices.push_back(mesh.indices[indexOffset + 0]);
        highlightedIndices.push_back(mesh.indices[indexOffset + 1]);
        highlightedIndices.push_back(mesh.indices[indexOffset + 2]);
    }

    if (highlightedIndices.empty())
    {
        error = "The selected segment contains no triangles.";
        return false;
    }

    const bgfx::Memory* imem = bgfx::copy(
        highlightedIndices.data(),
        static_cast<uint32_t>(highlightedIndices.size() * sizeof(uint32_t))
    );
    const bgfx::IndexBufferHandle ibh = bgfx::createIndexBuffer(imem, BGFX_BUFFER_INDEX32);
    if (!bgfx::isValid(ibh))
    {
        error = "Failed to create the selected-segment index buffer.";
        return false;
    }

    clearHighlightedSegment();
    highlightedSegmentIbh_ = ibh;
    highlightedSegmentIndexCount_ = static_cast<uint32_t>(highlightedIndices.size());
    return true;
}

bool Renderer::setSegmentBorderOverlay(const BorderCurveOverlay& overlay, std::string& error)
{
    if (!initialized_ || !bgfx::isValid(gpuMesh_.vbh) || !bgfx::isValid(gpuMesh_.ibh))
    {
        error = "Renderer mesh must be loaded before assigning a segment border overlay.";
        return false;
    }

    GpuMesh newSmoothedBorderMesh{};
    if (!uploadLineMesh(
            overlay.vertices,
            overlay.indices,
            "the smoothed segment border overlay",
            newSmoothedBorderMesh,
            error
        ))
    {
        return false;
    }

    GpuMesh newControlPolygonMesh{};
    if (!uploadLineMesh(
            overlay.controlVertices,
            overlay.controlIndices,
            "the Bezier control polygon overlay",
            newControlPolygonMesh,
            error
        ))
    {
        destroyGpuMeshHandles(newSmoothedBorderMesh);
        return false;
    }

    clearSegmentBorderOverlay();
    smoothedBorderMesh_ = newSmoothedBorderMesh;
    controlPolygonMesh_ = newControlPolygonMesh;
    return true;
}

void Renderer::clearSeedTriangle()
{
    destroyIndexBuffer(seedTriangleIbh_);
    seedTriangleIndices_.clear();
}

void Renderer::clearHighlightedSegment()
{
    destroyIndexBuffer(highlightedSegmentIbh_);
    highlightedSegmentIndexCount_ = 0;
}

void Renderer::clearTriangleGroups()
{
    destroyIndexBuffer(segmentBorderIbh_);
    segmentBorderIndexCount_ = 0;

    for (TriangleGroupDraw& groupDraw : triangleGroupDraws_)
    {
        destroyIndexBuffer(groupDraw.ibh);
    }

    triangleGroupDraws_.clear();
    clearSegmentBorderOverlay();
}

void Renderer::clearSegmentBorderOverlay()
{
    destroyGpuMeshHandles(smoothedBorderMesh_);
    destroyGpuMeshHandles(controlPolygonMesh_);
}

void Renderer::resize(uint32_t width, uint32_t height)
{
    if (!initialized_ || width == 0 || height == 0)
    {
        return;
    }

    bgfx::reset(width, height, BGFX_RESET_VSYNC);
}

void Renderer::renderScene(
    uint32_t width,
    uint32_t height,
    float modelRotation,
    const CameraSettings& cameraSettings,
    const RenderSettings& renderSettings,
    const BorderSettings& borderSettings
)
{
    if (!initialized_ || !bgfx::isValid(meshProgram_) || !bgfx::isValid(gpuMesh_.vbh) || !bgfx::isValid(gpuMesh_.ibh))
    {
        return;
    }

    const bgfx::Caps* caps = bgfx::getCaps();

    bgfx::setViewClear(0, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x303040ff, 1.0f, 0);
    bgfx::setViewRect(0, 0, 0, static_cast<uint16_t>(width), static_cast<uint16_t>(height));

    const CameraMatrices cameraMatrices = buildCameraMatrices(cameraSettings, width, height, caps->homogeneousDepth);
    bgfx::setViewTransform(0, cameraMatrices.view.data(), cameraMatrices.projection.data());

    float model[16];
    bx::mtxRotateY(model, modelRotation);

    const Float3 lightDir = normalize(
        {renderSettings.lightDirection[0], renderSettings.lightDirection[1], renderSettings.lightDirection[2]},
        {-0.45f, -0.9f, -0.25f}
    );
    const float baseColorUniform[4] = {renderSettings.baseColor[0], renderSettings.baseColor[1], renderSettings.baseColor[2], 1.0f};
    const float lightDirUniform[4] = {lightDir.x, lightDir.y, lightDir.z, renderSettings.lightIntensity};
    const float lightColorUniform[4] = {renderSettings.lightColor[0], renderSettings.lightColor[1], renderSettings.lightColor[2], 1.0f};
    const float cameraPosUniform[4] = {
        cameraMatrices.eyePosition[0],
        cameraMatrices.eyePosition[1],
        cameraMatrices.eyePosition[2],
        1.0f,
    };
    const float materialUniform[4] = {renderSettings.ambientStrength, renderSettings.specularStrength, renderSettings.shininess, 1.0f};
    const float surfaceDrawParams[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float groupDrawParams[4] = {
        0.0f,
        renderSettings.shadeByConfidence ? 1.0f : 0.0f,
        renderSettings.confidenceContrast,
        0.0f,
    };
    const float borderDrawParams[4] = {2.0e-6f, 0.0f, 0.0f, 0.0f};

    const uint64_t state = BGFX_STATE_WRITE_RGB
        | BGFX_STATE_WRITE_A
        | BGFX_STATE_WRITE_Z
        | BGFX_STATE_DEPTH_TEST_LESS
        | BGFX_STATE_MSAA;

    // Reuse the same shaded draw setup for the base mesh, groups, outlines, and seed overlays.
    const auto submitMeshPass =
        [&](bgfx::IndexBufferHandle ibh,
            uint32_t indexCount,
            const float color[4],
            const float material[4],
            const float drawParams[4],
            uint64_t drawState)
    {
        bgfx::setTransform(model);
        bgfx::setVertexBuffer(0, gpuMesh_.vbh);
        bgfx::setIndexBuffer(ibh, 0, indexCount);
        bgfx::setUniform(uBaseColor_, color);
        bgfx::setUniform(uLightDir_, lightDirUniform);
        bgfx::setUniform(uLightColor_, lightColorUniform);
        bgfx::setUniform(uCameraPos_, cameraPosUniform);
        bgfx::setUniform(uMaterial_, material);
        bgfx::setUniform(uDrawParams_, drawParams);
        bgfx::setState(drawState);
        bgfx::submit(0, meshProgram_);
    };

    const auto submitLinePass =
        [&](const GpuMesh& lineMesh, const float color[4], const float material[4], uint64_t drawState)
    {
        bgfx::setTransform(model);
        bgfx::setVertexBuffer(0, lineMesh.vbh);
        bgfx::setIndexBuffer(lineMesh.ibh, 0, lineMesh.indexCount);
        bgfx::setUniform(uBaseColor_, color);
        bgfx::setUniform(uLightDir_, lightDirUniform);
        bgfx::setUniform(uLightColor_, lightColorUniform);
        bgfx::setUniform(uCameraPos_, cameraPosUniform);
        bgfx::setUniform(uMaterial_, material);
        bgfx::setUniform(uDrawParams_, borderDrawParams);
        bgfx::setState(drawState);
        bgfx::submit(0, meshProgram_);
    };

    if (triangleGroupDraws_.empty())
    {
        submitMeshPass(
            gpuMesh_.ibh,
            gpuMesh_.indexCount,
            baseColorUniform,
            materialUniform,
            surfaceDrawParams,
            state
        );
    }
    else
    {
        for (const TriangleGroupDraw& groupDraw : triangleGroupDraws_)
        {
            const float groupColorUniform[4] = {groupDraw.color.x, groupDraw.color.y, groupDraw.color.z, 1.0f};
            submitMeshPass(
                groupDraw.ibh,
                groupDraw.indexCount,
                groupColorUniform,
                materialUniform,
                groupDrawParams,
                state
            );
        }
    }

    if (bgfx::isValid(highlightedSegmentIbh_) && highlightedSegmentIndexCount_ > 0)
    {
        const float highlightColorUniform[4] = {1.0f, 0.88f, 0.08f, 1.0f};
        const uint64_t highlightState = BGFX_STATE_WRITE_RGB
            | BGFX_STATE_WRITE_A
            | BGFX_STATE_DEPTH_TEST_LEQUAL
            | BGFX_STATE_MSAA;
        submitMeshPass(
            highlightedSegmentIbh_,
            highlightedSegmentIndexCount_,
            highlightColorUniform,
            materialUniform,
            surfaceDrawParams,
            highlightState
        );
    }

    const bool showOriginalBorders = borderSettings.displayMode == SegmentBorderDisplayMode::Original
        || borderSettings.displayMode == SegmentBorderDisplayMode::Both;
    const bool showSmoothedBorders = borderSettings.displayMode == SegmentBorderDisplayMode::Smoothed
        || borderSettings.displayMode == SegmentBorderDisplayMode::Both;
    const float borderMaterialUniform[4] = {1.0f, 0.0f, 1.0f, 0.0f};
    const uint64_t borderState = BGFX_STATE_WRITE_RGB
        | BGFX_STATE_WRITE_A
        | BGFX_STATE_DEPTH_TEST_LEQUAL
        | BGFX_STATE_PT_LINES
        | BGFX_STATE_LINEAA
        | BGFX_STATE_MSAA;

    if (borderSettings.visible && showOriginalBorders
        && bgfx::isValid(segmentBorderIbh_) && segmentBorderIndexCount_ > 0)
    {
        const float borderColorUniform[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        submitMeshPass(
            segmentBorderIbh_,
            segmentBorderIndexCount_,
            borderColorUniform,
            borderMaterialUniform,
            borderDrawParams,
            borderState
        );
    }

    if (borderSettings.visible && showSmoothedBorders
        && bgfx::isValid(smoothedBorderMesh_.vbh) && bgfx::isValid(smoothedBorderMesh_.ibh)
        && smoothedBorderMesh_.indexCount > 0)
    {
        const float smoothedBorderColorUniform[4] = {0.02f, 0.82f, 1.0f, 1.0f};
        submitLinePass(smoothedBorderMesh_, smoothedBorderColorUniform, borderMaterialUniform, borderState);
    }

    if (borderSettings.visible && showSmoothedBorders && borderSettings.showControlPolygon
        && bgfx::isValid(controlPolygonMesh_.vbh) && bgfx::isValid(controlPolygonMesh_.ibh)
        && controlPolygonMesh_.indexCount > 0)
    {
        const float controlPolygonColorUniform[4] = {1.0f, 0.30f, 0.04f, 1.0f};
        submitLinePass(controlPolygonMesh_, controlPolygonColorUniform, borderMaterialUniform, borderState);
    }

    if (bgfx::isValid(seedTriangleIbh_))
    {
        const float seedColorUniform[4] = {1.0f, 0.12f, 0.12f, 1.0f};

        const uint64_t seedState = BGFX_STATE_WRITE_RGB
            | BGFX_STATE_WRITE_A
            | BGFX_STATE_DEPTH_TEST_LEQUAL
            | BGFX_STATE_MSAA;
        submitMeshPass(
            seedTriangleIbh_,
            static_cast<uint32_t>(seedTriangleIndices_.size()),
            seedColorUniform,
            materialUniform,
            surfaceDrawParams,
            seedState
        );
    }
}

void Renderer::frame()
{
    if (initialized_)
    {
        bgfx::frame();
    }
}

const char* Renderer::rendererName() const
{
    if (!initialized_)
    {
        return "Unavailable";
    }

    return bgfx::getRendererName(bgfx::getRendererType());
}

void Renderer::destroyGpuMesh()
{
    destroyGpuMeshHandles(gpuMesh_);
}

void Renderer::shutdown()
{
    clearTriangleGroups();
    clearSeedTriangle();
    clearHighlightedSegment();
    destroyGpuMesh();

    destroyUniform(uBaseColor_);
    destroyUniform(uLightDir_);
    destroyUniform(uLightColor_);
    destroyUniform(uCameraPos_);
    destroyUniform(uMaterial_);
    destroyUniform(uDrawParams_);

    if (bgfx::isValid(meshProgram_))
    {
        bgfx::destroy(meshProgram_);
    }
    meshProgram_ = BGFX_INVALID_HANDLE;

    if (initialized_)
    {
        bgfx::shutdown();
        initialized_ = false;
    }
}
}
