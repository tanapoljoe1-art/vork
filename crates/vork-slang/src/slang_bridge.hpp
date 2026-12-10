// Shared narrow adapter for pinned Slang COM interfaces used by both the
// companion process (filesystem.cpp) and in-process checked sessions (inproc_session.cpp).
#pragma once
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <slang-com-ptr.h>
#include <slang.h>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using Read = int (*)(void *, int, const char *, const char *,
                     const unsigned char **, size_t *);
using Emit = void (*)(void *, int, const char *, const void *, size_t);

static inline bool same(const SlangUUID &a, const SlangUUID &b) {
  return !memcmp(&a, &b, sizeof(a));
}

struct Blob final : ISlangBlob {
  std::atomic<unsigned> refs{1};
  std::vector<unsigned char> bytes;
  Blob(const void *p, size_t n) : bytes(n + 1, 0) {
    if (n)
      memcpy(bytes.data(), p, n);
  }
  SlangResult SLANG_MCALL queryInterface(const SlangUUID &id,
                                         void **out) override {
    *out = nullptr;
    if (!same(id, ISlangUnknown::getTypeGuid()) &&
        !same(id, ISlangBlob::getTypeGuid()))
      return SLANG_E_NO_INTERFACE;
    *out = this;
    addRef();
    return SLANG_OK;
  }
  uint32_t SLANG_MCALL addRef() override { return ++refs; }
  uint32_t SLANG_MCALL release() override {
    auto n = --refs;
    if (!n)
      delete this;
    return n;
  }
  const void *SLANG_MCALL getBufferPointer() override { return bytes.data(); }
  size_t SLANG_MCALL getBufferSize() override { return bytes.size() - 1; }
};

struct Files final : ISlangFileSystemExt {
  void *context;
  Read read;
  Files(void *c, Read r) : context(c), read(r) {}
  // Request-scoped: the owner outlives the request and every borrowed pointer.
  uint32_t SLANG_MCALL addRef() override { return 1; }
  uint32_t SLANG_MCALL release() override { return 1; }
  void *SLANG_MCALL castAs(const SlangUUID &id) override {
    return same(id, ISlangUnknown::getTypeGuid()) ||
                   same(id, ISlangCastable::getTypeGuid()) ||
                   same(id, ISlangFileSystem::getTypeGuid()) ||
                   same(id, ISlangFileSystemExt::getTypeGuid())
               ? this
               : nullptr;
  }
  SlangResult SLANG_MCALL queryInterface(const SlangUUID &id,
                                         void **out) override {
    *out = castAs(id);
    return *out ? SLANG_OK : SLANG_E_NO_INTERFACE;
  }
  SlangResult blob(int op, const char *path, const char *extra,
                   ISlangBlob **out) {
    *out = nullptr;
    const unsigned char *bytes = nullptr;
    size_t size = 0;
    if (read(context, op, path, extra, &bytes, &size) < 0)
      return SLANG_E_NOT_FOUND;
    *out = new Blob(bytes, size);
    return SLANG_OK;
  }
  SlangResult SLANG_MCALL loadFile(const char *p, ISlangBlob **out) override {
    return blob(0, p, nullptr, out);
  }
  SlangResult SLANG_MCALL getFileUniqueIdentity(const char *p,
                                                ISlangBlob **out) override {
    return blob(1, p, nullptr, out);
  }
  SlangResult SLANG_MCALL calcCombinedPath(SlangPathType type, const char *from,
                                           const char *p,
                                           ISlangBlob **out) override {
    return blob(type == SLANG_PATH_TYPE_FILE ? 4 : 5, from, p, out);
  }
  SlangResult SLANG_MCALL getPathType(const char *p,
                                      SlangPathType *out) override {
    const unsigned char *data = nullptr;
    size_t n = 0;
    if (read(context, 2, p, nullptr, &data, &n) < 0 || n != 1)
      return SLANG_E_NOT_FOUND;
    *out = data[0] ? SLANG_PATH_TYPE_FILE : SLANG_PATH_TYPE_DIRECTORY;
    return SLANG_OK;
  }
  SlangResult SLANG_MCALL getPath(PathKind kind, const char *p,
                                  ISlangBlob **out) override {
    if (kind == PathKind::OperatingSystem) {
      *out = nullptr;
      return SLANG_E_NOT_IMPLEMENTED;
    }
    return blob(kind == PathKind::Canonical ? 1 : 3, p, nullptr, out);
  }
  void SLANG_MCALL clearCache() override {}
  SlangResult SLANG_MCALL enumeratePathContents(const char *,
                                                FileSystemContentsCallBack,
                                                void *) override {
    return SLANG_E_NOT_IMPLEMENTED;
  }
  OSPathKind SLANG_MCALL getOSPathKind() override { return OSPathKind::None; }
};

struct Writer final : ISlangWriter {
  void *context;
  Emit emit;
  int channel;
  std::vector<char> buffer;
  Writer(void *c, Emit e, int ch) : context(c), emit(e), channel(ch) {}
  uint32_t SLANG_MCALL addRef() override { return 1; }
  uint32_t SLANG_MCALL release() override { return 1; }
  SlangResult SLANG_MCALL queryInterface(const SlangUUID &id,
                                         void **out) override {
    *out = nullptr;
    if (!same(id, ISlangUnknown::getTypeGuid()) &&
        !same(id, ISlangWriter::getTypeGuid()))
      return SLANG_E_NO_INTERFACE;
    *out = this;
    return SLANG_OK;
  }
  char *SLANG_MCALL beginAppendBuffer(size_t n) override {
    buffer.resize(n);
    return buffer.data();
  }
  SlangResult SLANG_MCALL endAppendBuffer(char *p, size_t n) override {
    return write(p, n);
  }
  SlangResult SLANG_MCALL write(const char *p, size_t n) override {
    emit(context, channel, nullptr, p, n);
    return SLANG_OK;
  }
  void SLANG_MCALL flush() override {}
  SlangBool SLANG_MCALL isConsole() override { return false; }
  SlangResult SLANG_MCALL setMode(SlangWriterMode) override { return SLANG_OK; }
};

struct Library {
#ifdef _WIN32
  HMODULE handle;
  DWORD error = 0;
  Library(const char *path) : handle(nullptr) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1,
                                nullptr, 0);
    if (n) {
      std::vector<wchar_t> wide(n);
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide.data(),
                          n);
      handle = LoadLibraryExW(wide.data(), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                  LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    }
    if (!handle)
      error = GetLastError();
  }
  std::string failure() const {
    return " (Windows error " + std::to_string(error) + ")";
  }
  ~Library() {
    if (handle)
      FreeLibrary(handle);
  }
  void *symbol(const char *name) {
    return (void *)GetProcAddress(handle, name);
  }
#else
  void *handle;
  std::string load_error;
  Library(const char *path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
    if (!handle) {
      if (const char *message = dlerror())
        load_error = std::string(" (") + message + ")";
    }
  }
  ~Library() {
    if (handle)
      dlclose(handle);
  }
  void *symbol(const char *name) { return dlsym(handle, name); }
  const std::string &failure() const { return load_error; }
#endif
  template <typename T> T get(const char *name) {
    auto p = symbol(name);
    if (!p)
      throw std::runtime_error(std::string("missing Slang API: ") + name);
    return reinterpret_cast<T>(p);
  }
};
