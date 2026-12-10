// Narrow adapter for the pinned Slang COM interfaces. Rust owns filesystem
// observations and immutable replay; no Slang repro container is involved.
#include "slang_bridge.hpp"
#include "checked_imports.hpp"
#include "program-prelude.h"

static int vork_slang_compile(const char *library,
                                  const char *compilerDirectory, const std::string &materialModule, int argc,
                                  const char *const *argv, void *context,
                                  Read read, Emit emit, const char **route) noexcept {
  try {
    // One global session per companion; requests and resolver state stay fresh.
    static Library lib(library);
    if (!lib.handle)
      throw std::runtime_error(std::string("cannot load Slang library: ") +
                               library + lib.failure());
    auto create = lib.get<decltype(&spCreateSession)>("spCreateSession");
    auto destroy = lib.get<decltype(&spDestroySession)>("spDestroySession");
    auto requestCreate =
        lib.get<decltype(&spCreateCompileRequest)>("spCreateCompileRequest");
    auto requestDestroy =
        lib.get<decltype(&spDestroyCompileRequest)>("spDestroyCompileRequest");
    struct Session {
      SlangSession *p;
      decltype(destroy) drop;
      ~Session() {
        if (p)
          drop(p);
      }
    };
    static Session session{[&] {
      auto addBuiltins = lib.get<decltype(&spAddBuiltins)>("spAddBuiltins");
      auto global = create(nullptr);
      // Slang's builtin scope is outside program modules and their imports.
      // An authored PI or TAU therefore shadows the builtin with no source rewrite.
      if (global)
        addBuiltins(global, "<vork prelude>", programPrelude);
      return global;
    }(), destroy};
    if (!session.p)
      throw std::runtime_error("cannot create Slang session");
    // Slang's optional SPIR-V backends belong to the selected toolchain, not
    // this companion's executable directory (notably for Windows DLL loading).
    std::string libraryPath(library);
    auto libraryDirectory = libraryPath.substr(0, libraryPath.find_last_of("/\\"));
    for (auto backend : {SLANG_PASS_THROUGH_GLSLANG, SLANG_PASS_THROUGH_SPIRV_OPT,
                         SLANG_PASS_THROUGH_SPIRV_DIS, SLANG_PASS_THROUGH_SPIRV_LINK})
      session.p->setDownstreamCompilerPath(backend, libraryDirectory.c_str());
    if (!materialModule.empty()) {
      static ReflectionApi refl{
        lib.get<decltype(&spReflection_GetParameterCount)>("spReflection_GetParameterCount"),
        lib.get<decltype(&spReflection_GetParameterByIndex)>("spReflection_GetParameterByIndex"),
        lib.get<decltype(&spReflection_ToJson)>("spReflection_ToJson"),
        lib.get<decltype(&spReflectionVariableLayout_GetVariable)>("spReflectionVariableLayout_GetVariable"),
        lib.get<decltype(&spReflectionVariableLayout_GetTypeLayout)>("spReflectionVariableLayout_GetTypeLayout"),
        lib.get<decltype(&spReflectionVariable_GetName)>("spReflectionVariable_GetName"),
        lib.get<decltype(&spReflectionVariable_GetType)>("spReflectionVariable_GetType"),
        lib.get<decltype(&spReflectionTypeLayout_getKind)>("spReflectionTypeLayout_getKind"),
        lib.get<decltype(&spReflectionTypeLayout_GetElementTypeLayout)>("spReflectionTypeLayout_GetElementTypeLayout"),
        lib.get<decltype(&spReflectionTypeLayout_GetType)>("spReflectionTypeLayout_GetType"),
        lib.get<decltype(&spReflectionType_GetKind)>("spReflectionType_GetKind"),
        lib.get<decltype(&spReflectionType_GetFieldCount)>("spReflectionType_GetFieldCount"),
        lib.get<decltype(&spReflectionType_GetFieldByIndex)>("spReflectionType_GetFieldByIndex"),
        lib.get<decltype(&spReflectionType_GetScalarType)>("spReflectionType_GetScalarType"),
        lib.get<decltype(&spReflectionDecl_getChildrenCount)>("spReflectionDecl_getChildrenCount"),
        lib.get<decltype(&spReflectionDecl_getChild)>("spReflectionDecl_getChild"),
        lib.get<decltype(&spReflectionDecl_getKind)>("spReflectionDecl_getKind"),
        lib.get<decltype(&spReflectionDecl_getName)>("spReflectionDecl_getName"),
        lib.get<decltype(&spReflectionDecl_castToFunction)>("spReflectionDecl_castToFunction"),
        lib.get<decltype(&spReflectionFunction_GetResultType)>("spReflectionFunction_GetResultType"),
        lib.get<decltype(&spReflectionType_GetName)>("spReflectionType_GetName"),
      };
      static CheckedSlots slots;
      int status = slots.run(session.p, refl, compilerDirectory, materialModule,
                             argc, argv, context, read, emit, false);
      if (status > 0) {
        if (route)
          *route = status == 1 ? "fresh" : "reused";
        return 0;
      }
    }
    Files files(context, read);
    Writer stdoutWriter(context, emit, 1), stderrWriter(context, emit, 2);
    struct Request {
      SlangCompileRequest *p;
      decltype(requestDestroy) drop;
      ~Request() {
        if (p)
          drop(p);
      }
    } request{requestCreate(session.p), requestDestroy};
    auto r = request.p;
    if (!r)
      throw std::runtime_error("cannot create Slang request");
    r->setFileSystem(&files);
    r->setCommandLineCompilerMode();
    r->addSearchPath(compilerDirectory);
    r->setWriter(SLANG_WRITER_CHANNEL_STD_OUTPUT, &stdoutWriter);
    r->setWriter(SLANG_WRITER_CHANNEL_STD_ERROR, &stderrWriter);
    auto result = r->processCommandLineArguments(argv, argc);
    if (SLANG_SUCCEEDED(result))
      result = r->compile();
    const char *diagnostics = r->getDiagnosticOutput();
    if (diagnostics)
      emit(context, 2, nullptr, diagnostics, strlen(diagnostics));
    if (SLANG_FAILED(result))
      return result;
    // Let the same command-line output writer as slangc associate targets,
    // entry points and reflection outputs. All destinations belong to the
    // caller's workspace; only input resolution uses our filesystem.
    for (int i = 0; i + 1 < argc; i++) {
      if (!strcmp(argv[i], "-depfile")) {
        // Dependency paths are delivered separately; Rust serializes the
        // existing depfile format without interpreting Slang source.
        for (int d = 0; d < r->getDependencyFileCount(); d++) {
          auto p = r->getDependencyFilePath(d);
          emit(context, 3, argv[i + 1], p, strlen(p));
        }
        ++i;
      }
    }
    return 0;
  } catch (const std::exception &e) {
    emit(context, 2, nullptr, e.what(), strlen(e.what()));
    return -1;
  } catch (...) {
    const char *error = "unexpected exception in Slang filesystem adapter";
    emit(context, 2, nullptr, error, strlen(error));
    return -1;
  }
}

// The adapter runs in the existing guarded compiler process group. Besides
// crash isolation this gives Slang's AST/debug outputs a request-local cwd.
#include <cstdio>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <cstdint>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
static FILE *protocolOut;
static void put64(uint64_t n) {
  for (int i = 0; i < 8; i++)
    std::fputc((n >> (8 * i)) & 255, protocolOut);
}
static uint64_t get64() {
  uint64_t n = 0;
  for (int i = 0; i < 8; i++) {
    int c = std::getchar();
    if (c == EOF)
      std::exit(2);
    n |= uint64_t(c) << (8 * i);
  }
  return n;
}
static void put(const void *p, size_t n) {
  put64(n);
  if (n && std::fwrite(p, 1, n, protocolOut) != n)
    std::exit(2);
}
static void string(const char *p) { put(p, p ? std::strlen(p) : 0); }
static int remoteRead(void *context, int op, const char *p, const char *extra,
                      const unsigned char **data, size_t *size) {
  std::fputc('R', protocolOut);
  put64(op);
  string(p);
  string(extra);
  std::fflush(protocolOut);
  auto n = get64();
  if (n == UINT64_MAX)
    return -1;
  auto &bytes = *(std::vector<unsigned char> *)context;
  bytes.resize(n);
  if (n && std::fread(bytes.data(), 1, n, stdin) != n)
    std::exit(2);
  *data = bytes.data();
  *size = bytes.size();
  return 0;
}
static void remoteEmit(void *, int channel, const char *name, const void *data,
                       size_t size) {
  std::fputc('E', protocolOut);
  put64(channel);
  string(name);
  put(data, size);
  std::fflush(protocolOut);
}
int run(int argc, const char *const *argv) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  if (argc < 3)
    return 2;
  // Reserve the original stdout pipe for framing, then redirect incidental
  // compiler/downstream printf output to stderr. Registered Slang writers
  // still emit through the protocol, including -E and diagnostics.
#ifdef _WIN32
  protocolOut = _fdopen(_dup(_fileno(stdout)), "wb");
  _dup2(_fileno(stderr), _fileno(stdout));
#else
  protocolOut = fdopen(dup(fileno(stdout)), "wb");
  dup2(fileno(stderr), fileno(stdout));
#endif
  if (!protocolOut)
    return 2;
  put64(3);
  std::fflush(protocolOut);
  auto readString = []() {
    auto n = get64();
    if (n > 512 * 1024 * 1024) std::exit(2);
    std::string value(size_t(n), '\0');
    if (n && std::fread(value.data(), 1, size_t(n), stdin) != n) std::exit(2);
    return value;
  };
  while (true) {
    int tag = std::getchar();
    if (tag == EOF) return 0;
    // T is a test request with M's payload. Its extra event records which
    // path completed, so parity tests cannot pass by falling back twice.
    if (tag != 'C' && tag != 'M' && tag != 'T') return 2;
    auto materialModule = tag == 'C' ? std::string() : readString();
    auto directory = readString();
    auto count = get64();
    if (count > 65536) return 2;
    std::vector<std::string> arguments;
    for (uint64_t i = 0; i < count; ++i) arguments.push_back(readString());
    std::vector<const char *> pointers;
    for (const auto &argument : arguments) pointers.push_back(argument.c_str());
    std::vector<unsigned char> bytes;
    int result;
    const char *route = "ordinary";
    try {
      std::filesystem::current_path(std::filesystem::u8path(directory));
      result = vork_slang_compile(argv[1], argv[2], materialModule, int(count), pointers.data(),
                                  &bytes, remoteRead, remoteEmit, tag == 'T' ? &route : nullptr);
    } catch (const std::exception &e) {
      remoteEmit(nullptr, 2, nullptr, e.what(), strlen(e.what()));
      result = -1;
    }
    if (tag == 'T')
      remoteEmit(nullptr, 4, nullptr, route, strlen(route));
    std::fputc('D', protocolOut);
    put64(uint32_t(result));
    std::fflush(protocolOut);
  }
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
  std::vector<std::string> arguments;
  for (int i = 0; i < argc; i++) {
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                nullptr, 0, nullptr, nullptr);
    if (!n)
      return 2;
    std::string text(n, 0);
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, text.data(),
                        n, nullptr, nullptr);
    text.pop_back();
    arguments.push_back(std::move(text));
  }
  std::vector<const char *> pointers;
  for (auto &argument : arguments)
    pointers.push_back(argument.c_str());
  return run(argc, pointers.data());
}
#else
int main(int argc, char **argv) { return run(argc, argv); }
#endif
