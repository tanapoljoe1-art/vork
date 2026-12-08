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
#include <limits>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

struct VdbCursor {
    std::ifstream& in;
    uint64_t pos = 0;
    uint64_t limit = 0;

    void require(uint64_t n) const {
        if (pos > limit || n > limit - pos)
            throw std::runtime_error("truncated or corrupt OpenVDB file");
    }
    void read_bytes(void* dst, size_t n) {
        require(n);
        if (n == 0) return;
        in.read(reinterpret_cast<char*>(dst), std::streamsize(n));
        if (!in || size_t(in.gcount()) != n)
            throw std::runtime_error("unexpected end of OpenVDB file");
        pos += n;
    }
    template<typename T>
    T read_le() {
        T v{};
        read_bytes(&v, sizeof(T));
        return v;
    }
    void skip(uint64_t n) {
        require(n);
        pos += n;
        in.seekg(std::streamoff(pos), std::ios::beg);
        if (!in) throw std::runtime_error("OpenVDB seek failed");
    }
    void seek(uint64_t target) {
        if (target > limit) throw std::runtime_error("OpenVDB offset exceeds file size");
        pos = target;
        in.seekg(std::streamoff(pos), std::ios::beg);
        if (!in) throw std::runtime_error("OpenVDB seek failed");
    }
    void skip_string() {
        const uint32_t len = read_le<uint32_t>();
        skip(len);
    }
    std::string read_short_string(size_t max_keep) {
        const uint32_t len = read_le<uint32_t>();
        require(len);
        if (len <= max_keep) {
            std::string s(len, '\0');
            if (len > 0) read_bytes(&s[0], len);
            return s;
        }
        skip(len);
        return {};
    }
};

static void validate_metamap(VdbCursor& c, uint64_t file_size) {
    const uint32_t count = c.read_le<uint32_t>();
    if (uint64_t(count) > (c.limit - c.pos) / 12)
        throw std::runtime_error("OpenVDB metadata count exceeds file size");
    for (uint32_t i = 0; i < count; ++i) {
        c.skip_string();
        const std::string type_name = c.read_short_string(32);
        const uint32_t val_bytes = c.read_le<uint32_t>();
        c.require(val_bytes);
        if (type_name == "__delayedload" && val_bytes > 0) {
            if (val_bytes < 12)
                throw std::runtime_error("truncated OpenVDB DelayedLoadMetadata");
            const uint64_t end = c.pos + val_bytes;
            const uint32_t leaf_count = c.read_le<uint32_t>();
            if (uint64_t(leaf_count) > file_size / 64)
                throw std::runtime_error("OpenVDB DelayedLoadMetadata leaf count exceeds file size");
            c.seek(end);
        } else {
            c.skip(val_bytes);
        }
    }
}

// Pre-validate OpenVDB header, metadata, and grid descriptor bounds before
// passing an untrusted file to openvdb::io::File::open(), even when linked
// against an unpatched system OpenVDB library.
static void validate_vdb_envelope(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open OpenVDB file");
    const std::streampos end_pos = in.tellg();
    if (end_pos < std::streampos(0)) throw std::runtime_error("cannot determine OpenVDB file size");
    const uint64_t file_size = uint64_t(end_pos);
    in.seekg(0, std::ios::beg);

    VdbCursor c{in, 0, file_size};
    const int64_t magic = c.read_le<int64_t>();
    if (magic != 0x56444220LL) throw std::runtime_error("not a VDB file");
    const uint32_t file_version = c.read_le<uint32_t>();
    if (file_version < 221) throw std::runtime_error("unsupported VDB file version");
    (void)c.read_le<uint32_t>(); // library major
    (void)c.read_le<uint32_t>(); // library minor
    const uint8_t has_offsets = c.read_le<uint8_t>();
    if (file_version < 222) (void)c.read_le<uint8_t>(); // legacy compression flag
    c.skip(36); // UUID

    validate_metamap(c, file_size);

    const int32_t grid_count = c.read_le<int32_t>();
    if (grid_count < 0 || uint64_t(grid_count) > (file_size - c.pos) / 36)
        throw std::runtime_error("OpenVDB grid count exceeds file size");

    if (has_offsets != 0) {
        for (int32_t i = 0; i < grid_count; ++i) {
            const uint64_t desc_start = c.pos;
            c.skip_string(); // unique name
            c.skip_string(); // grid type
            const uint32_t parent_len = c.read_le<uint32_t>();
            c.skip(parent_len);
            const int64_t grid_pos = c.read_le<int64_t>();
            const int64_t block_pos = c.read_le<int64_t>();
            const int64_t grid_end = c.read_le<int64_t>();
            const uint64_t desc_end = c.pos;
            if (desc_end <= desc_start || grid_pos < int64_t(desc_end) ||
                grid_end < grid_pos || uint64_t(grid_end) > file_size)
                throw std::runtime_error("corrupt OpenVDB grid offsets");
            if (parent_len == 0 && (block_pos < grid_pos || block_pos > grid_end))
                throw std::runtime_error("corrupt OpenVDB grid block offset");

            VdbCursor grid_cur{in, uint64_t(grid_pos), uint64_t(grid_end)};
            grid_cur.seek(uint64_t(grid_pos));
            if (file_version >= 222) (void)grid_cur.read_le<uint32_t>();
            validate_metamap(grid_cur, file_size);
            grid_cur.skip_string(); // transform map type

            c.seek(uint64_t(grid_end));
        }
    } else if (grid_count > 0) {
        c.skip_string(); // unique name
        c.skip_string(); // grid type
        c.skip_string(); // instance parent name
        c.skip(24);      // 3 int64 offsets
        if (file_version >= 222) (void)c.read_le<uint32_t>();
        validate_metamap(c, file_size);
        c.skip_string(); // transform map type
    }
}

} // namespace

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
            validate_vdb_envelope(argv[1]);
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
