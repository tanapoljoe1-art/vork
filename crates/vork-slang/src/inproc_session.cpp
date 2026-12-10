// In-process per-thread libslang session bridge for fast checked material
// compilation, -E token preprocessing, and stdlib .slang-module precompilation.
// Ordinary requests and crash-isolated fallback remain in vork-slang-filesystem.
#include "slang_bridge.hpp"
#include "checked_imports.hpp"
#include "program-prelude.h"
#include <mutex>

namespace {

std::mutex gLibraryMutex;
std::map<std::string, Library *> gLibraries;

Library *loadSharedLibrary(const char *path, std::string &err) {
  std::lock_guard<std::mutex> lock(gLibraryMutex);
  auto it = gLibraries.find(path);
  if (it != gLibraries.end())
    return it->second;
  auto *lib = new Library(path);
  if (!lib->handle) {
    err = std::string("cannot load Slang library: ") + path + lib->failure();
    delete lib;
    return nullptr;
  }
  gLibraries.emplace(path, lib);
  return lib;
}

} // namespace

struct VorkInprocWorker {
  Library *lib = nullptr;
  SlangSession *global = nullptr;
  decltype(&spDestroySession) destroySession = nullptr;
  decltype(&spCreateCompileRequest) createRequest = nullptr;
  decltype(&spDestroyCompileRequest) destroyRequest = nullptr;
  ReflectionApi refl{};
  CheckedSlots slots;

  ~VorkInprocWorker() {
    slots.native.session.setNull();
    slots.cameraEval.session.setNull();
    slots.hitEval.session.setNull();
    slots.effects.session.setNull();
    slots.wrapper.session.setNull();
    slots.identity.session.setNull();
    slots.engine.session.setNull();
    if (global && destroySession)
      destroySession(global);
  }
};

static void writeErr(char *buf, size_t cap, const std::string &msg) {
  if (!buf || cap == 0)
    return;
  size_t n = msg.size() < cap - 1 ? msg.size() : cap - 1;
  if (n)
    memcpy(buf, msg.data(), n);
  buf[n] = '\0';
}

extern "C" {

VorkInprocWorker *vork_slang_inproc_create(const char *library, char *errBuf,
                                           size_t errCap) {
  try {
    std::string err;
    Library *lib = loadSharedLibrary(library, err);
    if (!lib) {
      writeErr(errBuf, errCap, err);
      return nullptr;
    }
    auto create = lib->get<decltype(&spCreateSession)>("spCreateSession");
    auto destroy = lib->get<decltype(&spDestroySession)>("spDestroySession");
    auto addBuiltins = lib->get<decltype(&spAddBuiltins)>("spAddBuiltins");
    auto reqCreate =
        lib->get<decltype(&spCreateCompileRequest)>("spCreateCompileRequest");
    auto reqDestroy =
        lib->get<decltype(&spDestroyCompileRequest)>("spDestroyCompileRequest");

    SlangSession *global = create(nullptr);
    if (!global) {
      writeErr(errBuf, errCap, "cannot create Slang session");
      return nullptr;
    }
    addBuiltins(global, "<vork prelude>", programPrelude);
    std::string libraryPath(library);
    auto slash = libraryPath.find_last_of("/\\");
    if (slash != std::string::npos) {
      auto libraryDirectory = libraryPath.substr(0, slash);
      for (auto backend :
           {SLANG_PASS_THROUGH_GLSLANG, SLANG_PASS_THROUGH_SPIRV_OPT,
            SLANG_PASS_THROUGH_SPIRV_DIS, SLANG_PASS_THROUGH_SPIRV_LINK})
        global->setDownstreamCompilerPath(backend, libraryDirectory.c_str());
    }

    auto *w = new VorkInprocWorker();
    w->lib = lib;
    w->global = global;
    w->destroySession = destroy;
    w->createRequest = reqCreate;
    w->destroyRequest = reqDestroy;
    w->refl = ReflectionApi{
        lib->get<decltype(&spReflection_GetParameterCount)>(
            "spReflection_GetParameterCount"),
        lib->get<decltype(&spReflection_GetParameterByIndex)>(
            "spReflection_GetParameterByIndex"),
        lib->get<decltype(&spReflection_ToJson)>("spReflection_ToJson"),
        lib->get<decltype(&spReflectionVariableLayout_GetVariable)>(
            "spReflectionVariableLayout_GetVariable"),
        lib->get<decltype(&spReflectionVariableLayout_GetTypeLayout)>(
            "spReflectionVariableLayout_GetTypeLayout"),
        lib->get<decltype(&spReflectionVariable_GetName)>(
            "spReflectionVariable_GetName"),
        lib->get<decltype(&spReflectionVariable_GetType)>(
            "spReflectionVariable_GetType"),
        lib->get<decltype(&spReflectionTypeLayout_getKind)>(
            "spReflectionTypeLayout_getKind"),
        lib->get<decltype(&spReflectionTypeLayout_GetElementTypeLayout)>(
            "spReflectionTypeLayout_GetElementTypeLayout"),
        lib->get<decltype(&spReflectionTypeLayout_GetType)>(
            "spReflectionTypeLayout_GetType"),
        lib->get<decltype(&spReflectionType_GetKind)>(
            "spReflectionType_GetKind"),
        lib->get<decltype(&spReflectionType_GetFieldCount)>(
            "spReflectionType_GetFieldCount"),
        lib->get<decltype(&spReflectionType_GetFieldByIndex)>(
            "spReflectionType_GetFieldByIndex"),
        lib->get<decltype(&spReflectionType_GetScalarType)>(
            "spReflectionType_GetScalarType"),
        lib->get<decltype(&spReflectionDecl_getChildrenCount)>(
            "spReflectionDecl_getChildrenCount"),
        lib->get<decltype(&spReflectionDecl_getChild)>(
            "spReflectionDecl_getChild"),
        lib->get<decltype(&spReflectionDecl_getKind)>(
            "spReflectionDecl_getKind"),
        lib->get<decltype(&spReflectionDecl_getName)>(
            "spReflectionDecl_getName"),
        lib->get<decltype(&spReflectionDecl_castToFunction)>(
            "spReflectionDecl_castToFunction"),
        lib->get<decltype(&spReflectionFunction_GetResultType)>(
            "spReflectionFunction_GetResultType"),
        lib->get<decltype(&spReflectionType_GetName)>(
            "spReflectionType_GetName"),
    };
    return w;
  } catch (const std::exception &e) {
    writeErr(errBuf, errCap, e.what());
    return nullptr;
  } catch (...) {
    writeErr(errBuf, errCap, "unexpected exception initializing Slang worker");
    return nullptr;
  }
}

void vork_slang_inproc_destroy(VorkInprocWorker *w) { delete w; }

int vork_slang_inproc_compile(VorkInprocWorker *w,
                              const char *compilerDirectory,
                              const char *materialModule, int argc,
                              const char *const *argv, void *context, Read read,
                              Emit emit, int inMemoryOutput) {
  if (!w || !materialModule || !*materialModule)
    return 0;
  try {
    return w->slots.run(w->global, w->refl, compilerDirectory,
                        std::string(materialModule), argc, argv, context, read,
                        emit, inMemoryOutput != 0);
  } catch (const std::exception &e) {
    emit(context, 2, nullptr, e.what(), strlen(e.what()));
    return -1;
  } catch (...) {
    const char *error = "unexpected exception in in-process Slang compile";
    emit(context, 2, nullptr, error, strlen(error));
    return -1;
  }
}

int vork_slang_inproc_preprocess(VorkInprocWorker *w,
                                 const char *compilerDirectory, int argc,
                                 const char *const *argv, void *context,
                                 Read read, Emit emit) {
  if (!w)
    return -1;
  try {
    Files files(context, read);
    Writer stdoutWriter(context, emit, 1), stderrWriter(context, emit, 2);
    struct Request {
      SlangCompileRequest *p;
      decltype(&spDestroyCompileRequest) drop;
      ~Request() {
        if (p)
          drop(p);
      }
    } request{w->createRequest(w->global), w->destroyRequest};
    auto r = request.p;
    if (!r)
      return -1;
    r->setFileSystem(&files);
    r->setCommandLineCompilerMode();
    r->addSearchPath(compilerDirectory);
    r->setWriter(SLANG_WRITER_CHANNEL_STD_OUTPUT, &stdoutWriter);
    r->setWriter(SLANG_WRITER_CHANNEL_STD_ERROR, &stderrWriter);
    auto result = r->processCommandLineArguments(argv, argc);
    if (SLANG_SUCCEEDED(result))
      result = r->compile();
    const char *diagnostics = r->getDiagnosticOutput();
    if (diagnostics && *diagnostics)
      emit(context, 2, nullptr, diagnostics, strlen(diagnostics));
    return SLANG_SUCCEEDED(result) ? 0 : result;
  } catch (const std::exception &e) {
    emit(context, 2, nullptr, e.what(), strlen(e.what()));
    return -1;
  } catch (...) {
    return -1;
  }
}

int vork_slang_inproc_precompile(VorkInprocWorker *w,
                                 const char *compilerDirectory, int argc,
                                 const char *const *argv, int modCount,
                                 const char *const *modNames, void *context,
                                 Read read, Emit emit) {
  if (!w)
    return -1;
  try {
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i)
      args.push_back(argv[i]);
    args.push_back("-I");
    args.push_back(Resolver::path(compilerDirectory));
    std::vector<const char *> ptrs;
    ptrs.reserve(args.size());
    for (auto &a : args)
      ptrs.push_back(a.c_str());

    Files files(context, read);
    slang::SessionDesc desc;
    ComPtr<ISlangUnknown> allocation;
    if (SLANG_FAILED(w->global->parseCommandLineArguments(
            ptrs.size(), ptrs.data(), &desc, allocation.writeRef())))
      return -1;
    desc.fileSystem = &files;
    ComPtr<slang::ISession> session;
    if (SLANG_FAILED(w->global->createSession(desc, session.writeRef())))
      return -1;

    for (int i = 0; i < modCount; ++i) {
      ComPtr<slang::IBlob> diag;
      slang::IModule *m = nullptr;
      for (SlangInt li = 0; li < session->getLoadedModuleCount(); ++li) {
        auto *existing = session->getLoadedModule(li);
        if (existing && existing->getName() &&
            std::strcmp(existing->getName(), modNames[i]) == 0) {
          m = existing;
          break;
        }
      }
      if (!m) {
        std::string vpath = std::string("/__vork_unit/") + modNames[i] + ".slang";
        const unsigned char *bytes = nullptr;
        size_t sz = 0;
        if (read(context, 0, vpath.c_str(), nullptr, &bytes, &sz) == 0 && bytes) {
          std::string body(reinterpret_cast<const char *>(bytes), sz);
          m = session->loadModuleFromSourceString(
              modNames[i], vpath.c_str(), body.c_str(), diag.writeRef());
        } else {
          m = session->loadModule(modNames[i], diag.writeRef());
        }
      }
      if (!m || (diag && diag->getBufferSize()))
        continue;
      ComPtr<ISlangBlob> blob;
      if (SLANG_SUCCEEDED(m->serialize(blob.writeRef())) && blob &&
          blob->getBufferSize() > 0) {
        emit(context, 8, modNames[i], blob->getBufferPointer(),
             blob->getBufferSize());
      }
    }
    return 0;
  } catch (const std::exception &e) {
    emit(context, 2, nullptr, e.what(), strlen(e.what()));
    return -1;
  } catch (...) {
    return -1;
  }
}

} // extern "C"
