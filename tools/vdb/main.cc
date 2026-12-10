// Private loader protocol; stdout is binary, diagnostics go to stderr.
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <nanovdb/io/IO.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/tools/GridStats.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void word(uint32_t v) {
    const char b[] = {char(v), char(v >> 8), char(v >> 16), char(v >> 24)};
    std::cout.write(b, 4);
}
static void real(float v) {
    if (!std::isfinite(v)) throw std::runtime_error("nonfinite grid bounds");
    uint32_t bits; std::memcpy(&bits, &v, 4); word(bits);
}
template<typename T>
static void emit(nanovdb::GridHandle<nanovdb::HostBuffer>& handle, uint32_t width) {
    auto* grid = handle.grid<T>();
    if (!grid) throw std::runtime_error("wrong-type grid");
    if (handle.bufferSize() > UINT32_MAX || handle.bufferSize() % 4)
        throw std::runtime_error("grid exceeds loader buffer limit");
    if (!grid->hasBBox()) nanovdb::tools::updateGridStats(grid, nanovdb::tools::StatsMode::BBox);
    if (grid->isEmpty()) throw std::runtime_error("empty grid");
    const auto& bounds = grid->worldBBox();
    // Grid world space is the volume geometry's object-local space (USD).
    std::cout.write("VORKVDB1", 8);
    word(width); word(uint32_t(handle.bufferSize()));
    for (int i=0; i<3; ++i) real(float(bounds.min()[i]));
    for (int i=0; i<3; ++i) real(float(bounds.max()[i]));
    std::cout.write(reinterpret_cast<const char*>(handle.data()), handle.bufferSize());
    if (!std::cout) throw std::runtime_error("writing grid buffer failed");
}
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
            std::cout << "vork-vdb 1\n";
            return 0;
        }
        if (argc != 4) throw std::runtime_error("usage: vork-vdb FILE GRID f32|vec3");
#ifdef _WIN32
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        const std::string type(argv[3]);
        if (type != "f32" && type != "vec3") throw std::runtime_error("expected f32 or vec3");
        nanovdb::GridHandle<nanovdb::HostBuffer> handle;
        const auto ext = std::filesystem::path(argv[1]).extension();
        if (ext == ".vdb") {
            openvdb::initialize();
            openvdb::io::File file(argv[1]);
            file.open(/*delayLoad=*/false);
            auto grid = file.readGrid(argv[2]);
            file.close();
            if (!grid || !grid->transform().isLinear())
                throw std::runtime_error("grid requires an affine transform");
            if (type == "f32") {
                auto scalar = openvdb::gridPtrCast<openvdb::FloatGrid>(grid);
                if (!scalar) throw std::runtime_error("grid voxel type differs from buffer.type");
                handle = nanovdb::tools::createNanoGrid(*scalar);
            } else {
                auto vector = openvdb::gridPtrCast<openvdb::Vec3SGrid>(grid);
                if (!vector) throw std::runtime_error("grid voxel type differs from buffer.type");
                handle = nanovdb::tools::createNanoGrid(*vector);
            }
        } else if (ext == ".nvdb") {
            std::ifstream input(argv[1], std::ios::binary);
            if (!input) throw std::runtime_error("cannot open NanoVDB file");
            // The named-grid reader probes a raw header, then rewinds. A short
            // read must stop it before the rewind leaves the stream in failbit.
            input.exceptions(std::ios::badbit | std::ios::failbit);
            try {
                handle = nanovdb::io::readGrid<nanovdb::HostBuffer>(
                    input, std::string(argv[2]), nanovdb::HostBuffer{});
            } catch (const std::ios_base::failure&) {
                throw std::runtime_error("failed to read NanoVDB file while looking for grid '" +
                                         std::string(argv[2]) + "'");
            }
        } else throw std::runtime_error("expected .vdb or .nvdb");
        if (type == "f32") emit<float>(handle, 1);
        else emit<nanovdb::Vec3f>(handle, 3);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vork-vdb: " << e.what() << '\n';
        return 1;
    }
}
