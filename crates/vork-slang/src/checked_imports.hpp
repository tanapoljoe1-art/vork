// See checked_imports.md for the request selection and parity contract.
// Each checked session owns one import graph. Replay every observed file query
// before reusing it, including unsuccessful lookups. A changed file, alias,
// search path or define starts a new graph. Only the generated entry and its
// authored source share a private module name inside that graph.
using Slang::ComPtr;
namespace {
namespace checked_import_rules {
constexpr char rootFilename[] = "program.slang";
constexpr char entryName[] = "vork_entry";
constexpr char nativeRootFilename[] = "path_material.slang";
constexpr char nativeEntryName[] = "path_material";
constexpr char cameraEvalRootFilename[] = "camera_program_eval_unit.slang";
constexpr char cameraEvalEntryName[] = "camera_program_eval";
constexpr char hitEvalRootFilename[] = "hit_program_eval_unit.slang";
constexpr char hitEvalEntryName[] = "hit_program_eval";
const std::string logicalRoot = "/__vork_unit";
const std::string privatePrefix = "__vork_checked_";
// Wire spellings sent by Rust's CheckedImport. Other nonempty names are
// native material module names.
constexpr char identityMode[] = "@identity";
constexpr char idProbeMode[] = "@idprobe";
constexpr char probeMode[] = "@probe";
constexpr char effectsMode[] = "@effects";
constexpr char wrapperMode[] = "@wrapper";
constexpr char dualMode[] = "@dual";
constexpr char engineMode[] = "@engine";
constexpr char wrapperEntryName[] = "vork_wrapper_entry";
constexpr unsigned rootLimit = 128;
constexpr int peekOpFlag = 0x100;
constexpr char outputFlag[] = "-o";
constexpr char depfileFlag[] = "-depfile";
constexpr char reflectionFlag[] = "-reflection-json";
constexpr char includeFlag[] = "-I";
constexpr const char *identityOnlyFlags[] = {"-no-codegen", "-dump-ast"};
constexpr const char *requestOnlyFlags[] = {"-entry", "-stage", "-notes-disable"};

bool validDynamicModule(const std::string &name) {
  return !name.empty() && name[0] != '@' &&
         name.find('/') == std::string::npos &&
         name.find('\\') == std::string::npos &&
         name.find("..") == std::string::npos &&
         name.find('\0') == std::string::npos &&
         name.find(privatePrefix) == std::string::npos;
}

template <size_t N>
bool contains(const char *const (&flags)[N], const std::string &arg) {
  for (auto flag : flags)
    if (arg == flag)
      return true;
  return false;
}
} // namespace checked_import_rules

using namespace checked_import_rules;
struct Resolver {
  void *context{};
  Read remote{};
  std::string root, answer, dynamicModule;
  bool privatePathReferenced = false;
  using Key = std::pair<int, std::string>;
  using Value = std::optional<std::string>;
  std::map<Key, Value> reads;
  std::set<Key> recorded;
  std::vector<std::string> searchRoots;

  static std::string stripTrailingSlash(std::string s) {
    while (s.size() > 1 && s.back() == '/')
      s.pop_back();
    return s;
  }

  static std::string stripLeadingParents(std::string s) {
    while (s.compare(0, 3, "../") == 0)
      s.erase(0, 3);
    const std::string unitPrefix = logicalRoot.substr(1) + "/";
    if (s.compare(0, unitPrefix.size(), unitPrefix) == 0)
      s.erase(0, unitPrefix.size());
    return s;
  }

  static std::string stemOf(const std::string &rel) {
    std::string clean = stripLeadingParents(rel);
    auto slash = clean.find_last_of('/');
    auto dot = clean.find_last_of('.');
    std::string s = (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        ? clean.substr(0, dot)
        : clean;
    // Slang maps '_' in module names to '-' when probing hyphenated filenames.
    for (auto &c : s)
      if (c == '-')
        c = '_';
    return s;
  }

  bool matchesDeps(const std::string &normalizedPath,
                   const std::set<std::string> &depStems,
                   const std::set<std::string> &depDirs) const {
    const std::string *bestRoot = nullptr;
    for (const auto &sr : searchRoots) {
      if (normalizedPath.size() > sr.size() &&
          normalizedPath.compare(0, sr.size(), sr) == 0 &&
          normalizedPath[sr.size()] == '/') {
        if (!bestRoot || sr.size() > bestRoot->size())
          bestRoot = &sr;
      }
    }
    if (!bestRoot)
      return true;
    auto rel = stripLeadingParents(normalizedPath.substr(bestRoot->size() + 1));
    return depStems.count(stemOf(rel)) > 0 || depDirs.count(rel) > 0;
  }

  bool isDynamicPath(const std::string &p) const {
    if (dynamicModule.empty())
      return false;
    auto slash = p.find_last_of('/');
    auto base = slash == std::string::npos ? p : p.substr(slash + 1);
    if (base.size() < dynamicModule.size() ||
        (base.size() > dynamicModule.size() && base[dynamicModule.size()] != '.'))
      return false;
    for (size_t i = 0; i < dynamicModule.size(); ++i) {
      char a = base[i], b = dynamicModule[i];
      if (a != b && !(b == '_' && a == '-'))
        return false;
    }
    return true;
  }

  // The filesystem callback joins paths using the host separator. Slang's
  // checked graph must use the same virtual spelling for every request.
  static std::string path(std::string s) {
#ifdef _WIN32
    for (auto &c : s)
      if (c == '\\')
        c = '/';
#endif
    return s;
  }
  static std::string rebase(const std::string &s, const std::string &from,
                            const std::string &to) {
    if (s == from)
      return to;
    if (s.compare(0, from.size() + 1, from + "/") == 0)
      return to + s.substr(from.size());
    return s;
  }
  Value askRaw(int op, const std::string &path, const char *extra = nullptr) {
    auto physical = rebase(Resolver::path(path), logicalRoot, root);
    auto tail = rebase(Resolver::path(extra ? extra : ""), logicalRoot, root);
    const unsigned char *data = nullptr;
    size_t size = 0;
    if (remote(context, op, physical.c_str(), tail.c_str(), &data, &size) < 0)
      return {};
    std::string value;
    if (size)
      value.assign(reinterpret_cast<const char *>(data), size);
    int baseOp = op & ~peekOpFlag;
    if (baseOp == 1 || baseOp >= 3)
      value = rebase(Resolver::path(std::move(value)), root, logicalRoot);
    return value;
  }
  Value ask(int op, const std::string &path, const char *extra = nullptr) {
    if (op <= 2)
      recorded.insert({op, Resolver::path(path)});
    return askRaw(op, path, extra);
  }
  Value peek(int op, const std::string &path) {
    return askRaw(op | peekOpFlag, path, nullptr);
  }
  static int read(void *ptr, int op, const char *p, const char *extra,
                  const unsigned char **data, size_t *size) {
    auto &self = *static_cast<Resolver *>(ptr);
    // Paths in an import literal may be absolute. The virtual root is
    // private to this cache and must never change an authored lookup.
    if (extra && path(extra).find(logicalRoot) == 0)
      self.privatePathReferenced = true;
    auto normalized = path(p);
    // On macOS Slang 2026.21, deserialized `.slang-module`s relativize their
    // `/__vork_unit/...` source paths against `cwd`, producing probes like
    // `<searchRoot>/../../../../../__vork_unit/vork.slang`. Those probes never
    // occur in source-only compiles and must neither leak into receipts nor
    // break `InputIdentity::closed()`.
    if (op <= 2 && normalized.find("/../") != std::string::npos) {
      const std::string marker = logicalRoot + "/";
      auto pos = normalized.rfind(marker);
      if (pos != std::string::npos && pos > 0) {
        if (normalized.compare(0, marker.size(), marker) == 0) {
          normalized = normalized.substr(pos);
          p = normalized.c_str();
        } else {
          return -1;
        }
      }
    }
    auto value = self.ask(op, p, extra);
    if (op <= 2 && !self.isDynamicPath(normalized))
      self.reads[{op, normalized}] = value;
    if (!value)
      return -1;
    self.answer = std::move(*value);
    *data = reinterpret_cast<const unsigned char *>(self.answer.data());
    *size = self.answer.size();
    return 0;
  }
  bool current() {
    for (auto &[key, old] : reads)
      if (peek(key.first, key.second) != old)
        return false;
    return true;
  }
  bool recordDepReads(const std::set<std::string> &depFiles,
                      const std::string &rootFile) {
    bool hasSubdirDep = false;
    for (const auto &p : depFiles) {
      if (p == rootFile)
        continue;
      if (p.compare(0, logicalRoot.size() + 1, logicalRoot + "/") != 0)
        continue;
      auto rel = p.substr(logicalRoot.size() + 1);
      if (rel.find('/') != std::string::npos) {
        hasSubdirDep = true;
        break;
      }
    }
    std::set<std::string> depStems, depDirs;
    for (const auto &p : depFiles) {
      if (p == rootFile)
        continue;
      if (p.compare(0, logicalRoot.size() + 1, logicalRoot + "/") != 0)
        continue;
      if (!recorded.count({0, p}))
        ask(0, p);
      auto rel = p.substr(logicalRoot.size() + 1);
      auto dot = rel.find_last_of('.');
      auto slash = rel.find_last_of('/');
      std::string rawStem = (dot != std::string::npos && (slash == std::string::npos || dot > slash))
          ? rel.substr(0, dot)
          : rel;
      // Slang searches every -I root for `<mod>.slang-module` before loading
      // `<mod>.slang`, and when a subdirectory module imports or includes a
      // workspace dependency it also searches `-I` roots preceding `logicalRoot`
      // (such as `compilerDirectory`) for `<dep>.slang`. When a precompiled
      // `.slang-module` hits in `logicalRoot` (or a reused session already
      // holds the module), Slang skips those probes. Record the canonical
      // probes here so receipts cover ordinary source-only `slangc` compiles
      // and remain worker-order-invariant; decline to ordinary fallback if an
      // external shadowing file actually exists at any probed path.
      auto probeAbsence = [&](const std::string &candidate) -> bool {
        if (!recorded.count({2, candidate})) {
          if (ask(2, candidate).has_value())
            return false;
        }
        return true;
      };
      auto probeMod = [&](const std::string &sr, const std::string &s) -> bool {
        return probeAbsence(sr + "/" + s + ".slang-module");
      };
      bool beforeLogical = true;
      for (const auto &sr : searchRoots) {
        if (sr == logicalRoot) {
          beforeLogical = false;
          continue;
        }
        if (!probeMod(sr, rawStem))
          return false;
        if (rawStem.find('_') != std::string::npos) {
          std::string hyphen = rawStem;
          for (auto &c : hyphen)
            if (c == '_')
              c = '-';
          if (!probeMod(sr, hyphen))
            return false;
        }
        if (beforeLogical && hasSubdirDep) {
          if (!probeAbsence(sr + "/" + rel))
            return false;
          if (rel.find('-') != std::string::npos) {
            std::string under = rel;
            for (auto &c : under)
              if (c == '-')
                c = '_';
            if (!probeAbsence(sr + "/" + under))
              return false;
          }
        }
      }
      auto stem = stemOf(rel);
      depStems.insert(stem);
      size_t pos = 0;
      while ((pos = rel.find('/', pos)) != std::string::npos) {
        depDirs.insert(rel.substr(0, pos));
        ++pos;
      }
    }
    for (const auto &[key, _] : reads) {
      if (recorded.count(key))
        continue;
      if (matchesDeps(key.second, depStems, depDirs))
        ask(key.first, key.second);
    }
    return true;
  }
};
struct ReflectionApi {
  decltype(&spReflection_GetParameterCount) getParameterCount;
  decltype(&spReflection_GetParameterByIndex) getParameterByIndex;
  decltype(&spReflection_ToJson) toJson;
  decltype(&spReflectionVariableLayout_GetVariable) varLayoutGetVariable;
  decltype(&spReflectionVariableLayout_GetTypeLayout) varLayoutGetTypeLayout;
  decltype(&spReflectionVariable_GetName) varGetName;
  decltype(&spReflectionVariable_GetType) varGetType;
  decltype(&spReflectionTypeLayout_getKind) typeLayoutGetKind;
  decltype(&spReflectionTypeLayout_GetElementTypeLayout) typeLayoutGetElementTypeLayout;
  decltype(&spReflectionTypeLayout_GetType) typeLayoutGetType;
  decltype(&spReflectionType_GetKind) typeGetKind;
  decltype(&spReflectionType_GetFieldCount) typeGetFieldCount;
  decltype(&spReflectionType_GetFieldByIndex) typeGetFieldByIndex;
  decltype(&spReflectionType_GetScalarType) typeGetScalarType;
  decltype(&spReflectionDecl_getChildrenCount) declGetChildrenCount;
  decltype(&spReflectionDecl_getChild) declGetChild;
  decltype(&spReflectionDecl_getKind) declGetKind;
  decltype(&spReflectionDecl_getName) declGetName;
  decltype(&spReflectionDecl_castToFunction) declCastToFunction;
  decltype(&spReflectionFunction_GetResultType) funcGetResultType;
  decltype(&spReflectionType_GetName) typeGetName;
};

struct CheckedImports {
  Resolver resolver;
  Files files{&resolver, Resolver::read};
  ComPtr<slang::ISession> session;
  std::vector<std::string> options;
  std::set<std::string> loadedDynamicModules;
  unsigned count = 0;
  bool compile(slang::IGlobalSession *global, const ReflectionApi &refl,
               const char *directory, int argc,
               const char *const *argv, bool identity, bool probe,
               const char *expectedRoot, const char *expectedEntry,
               const std::string &dynamicModule,
               void *context, Read read, Emit emit,
               bool inMemoryOutput = false,
               bool idProbe = false,
               bool dual = false) {
    auto main = std::filesystem::u8path(argv[0]);
    if (main.filename() != expectedRoot ||
        (!dynamicModule.empty() && !validDynamicModule(dynamicModule)))
      return false;
    resolver.root = main.parent_path().generic_u8string();
    resolver.dynamicModule = dynamicModule;
    resolver.context = context;
    resolver.remote = read;
    resolver.recorded.clear();
    std::string depfile, output, reflection, target;
    std::vector<std::string> args = {includeFlag, Resolver::path(directory)};
    std::vector<std::string> searchRoots = {Resolver::stripTrailingSlash(Resolver::path(directory))};
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (i + 1 < argc && a == "-target")
        target = argv[i + 1];
      if (i + 1 < argc && a == outputFlag)
        output = argv[++i];
      else if (i + 1 < argc && a == depfileFlag)
        depfile = argv[++i];
      else if (probe && i + 1 < argc && a == reflectionFlag)
        reflection = argv[++i];
      // Only the ordinary request dumps ASTs for source diagnostics.
      else if ((identity || probe || idProbe) && contains(identityOnlyFlags, a))
        continue;
      else if (i + 1 < argc &&
               contains(requestOnlyFlags, a))
        ++i;
      else if (i + 1 < argc && a == includeFlag) {
        args.push_back(a);
        auto rebased = Resolver::rebase(Resolver::path(argv[++i]), resolver.root, logicalRoot);
        searchRoots.push_back(Resolver::stripTrailingSlash(rebased));
        args.push_back(std::move(rebased));
      } else
        args.push_back(a);
    }
    if ((!identity && !idProbe && !probe && !dual && output.empty()) ||
        (probe && !inMemoryOutput && reflection.empty()) || depfile.empty())
      return false;
    resolver.searchRoots = std::move(searchRoots);
    // Slang retains every loaded module until its session is destroyed.
    // Bound that working set on scenes with arbitrarily many materials.
    if (!session || args != options || count >= rootLimit ||
        (!dynamicModule.empty() && loadedDynamicModules.count(dynamicModule)) ||
        !resolver.current()) {
      resolver.privatePathReferenced = false;
      count = 0;
      session.setNull();
      resolver.reads.clear();
      loadedDynamicModules.clear();
      std::vector<const char *> pointers;
      for (auto &arg : args)
        pointers.push_back(arg.c_str());
      slang::SessionDesc desc;
      ComPtr<ISlangUnknown> allocation;
      if (SLANG_FAILED(global->parseCommandLineArguments(
              pointers.size(), pointers.data(), &desc, allocation.writeRef())))
        return false;
      desc.fileSystem = &files;
      if (SLANG_FAILED(global->createSession(desc, session.writeRef())))
        return false;
      options = std::move(args);
    }
    auto mainPath = logicalRoot + "/" + main.filename().generic_u8string();
    if (identity || idProbe) {
      // The token pass replays Slang's file type and canonical-name probes.
      resolver.ask(2, mainPath);
      resolver.ask(1, mainPath);
    }
    auto src = resolver.ask(0, mainPath);
    if (!src || src->find('\0') != std::string::npos ||
        src->find(privatePrefix) != std::string::npos ||
        src->find(logicalRoot) != std::string::npos)
      return false;

    auto scanImportStems = [](const std::string &text, std::vector<std::string> &out) {
      auto isIdentStart = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
      };
      auto isIdent = [&](unsigned char c) {
        return isIdentStart(c) || (c >= '0' && c <= '9');
      };
      size_t i = 0, n = text.size();
      while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '/' && i + 1 < n && text[i + 1] == '/') {
          i += 2;
          while (i < n && text[i] != '\n') ++i;
          continue;
        }
        if (c == '/' && i + 1 < n && text[i + 1] == '*') {
          i += 2;
          while (i + 1 < n && !(text[i] == '*' && text[i + 1] == '/')) ++i;
          i = (i + 1 < n) ? i + 2 : n;
          continue;
        }
        if (c == '"' || c == '\'') {
          char q = text[i++];
          while (i < n && text[i] != q) {
            if (text[i] == '\\' && i + 1 < n) i += 2;
            else ++i;
          }
          if (i < n) ++i;
          continue;
        }
        if (isIdentStart(c)) {
          size_t start = i++;
          while (i < n && isIdent(static_cast<unsigned char>(text[i]))) ++i;
          if (i - start == 6 && text.compare(start, 6, "import") == 0) {
            size_t j = i;
            while (j < n && (text[j] == ' ' || text[j] == '\t' || text[j] == '\r' || text[j] == '\n')) ++j;
            if (j < n && isIdentStart(static_cast<unsigned char>(text[j]))) {
              std::string stem;
              while (j < n) {
                size_t seg = j;
                while (j < n && isIdent(static_cast<unsigned char>(text[j]))) ++j;
                if (j == seg) { stem.clear(); break; }
                if (!stem.empty()) stem.push_back('/');
                stem.append(text, seg, j - seg);
                while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
                if (j < n && text[j] == '.') {
                  ++j;
                  while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
                  continue;
                }
                break;
              }
              while (j < n && (text[j] == ' ' || text[j] == '\t' || text[j] == '\r' || text[j] == '\n')) ++j;
              if (!stem.empty() && j < n && text[j] == ';') {
                out.push_back(std::move(stem));
              }
            }
          }
          continue;
        }
        ++i;
      }
    };

    auto collectDeps = [&](slang::IModule *mod, const std::string &rf,
                           SlangInt loadedBefore,
                           std::vector<std::string> &dependencies,
                           std::set<std::string> &depFiles) -> bool {
      dependencies.clear();
      depFiles.clear();
      for (int i = 0; i < mod->getDependencyFileCount(); ++i) {
        auto p = Resolver::path(mod->getDependencyFilePath(i));
        depFiles.insert(p);
        if (p == rf)
          p = mainPath;
        else if (p.find(privatePrefix) != std::string::npos ||
                 p.compare(0, logicalRoot.size() + 1, logicalRoot + "/") != 0)
          return false;
        else if (!loadedDynamicModules.empty()) {
          auto slash = p.find_last_of('/');
          auto base = slash == std::string::npos ? p : p.substr(slash + 1);
          auto dot = base.find('.');
          auto stem = dot == std::string::npos ? base : base.substr(0, dot);
          if (stem != dynamicModule && loadedDynamicModules.count(stem))
            return false;
        }
        dependencies.push_back(Resolver::rebase(p, logicalRoot, resolver.root));
      }
      // On macOS Slang 2026.21, deserialized `.slang-module` binaries report
      // `getDependencyFileCount() == 0` and are omitted from importing modules'
      // dependency lists. Recover the exact transitive set of workspace
      // `.slang-module`s referenced by this root without leaking unrelated
      // modules loaded by earlier materials in the same session.
      constexpr const char modExt[] = ".slang-module";
      constexpr size_t modExtLen = sizeof(modExt) - 1;
      std::map<std::string, std::string> loadedPrecompiled;
      std::vector<std::string> queue;
      for (SlangInt li = 0; li < session->getLoadedModuleCount(); ++li) {
        auto *lm = session->getLoadedModule(li);
        if (!lm || lm == mod) continue;
        const char *fp = lm->getFilePath();
        if (!fp) continue;
        auto p = Resolver::path(fp);
        if (p.compare(0, logicalRoot.size() + 1, logicalRoot + "/") != 0)
          continue;
        if (p.size() <= modExtLen ||
            p.compare(p.size() - modExtLen, modExtLen, modExt) != 0)
          continue;
        auto relMod = p.substr(logicalRoot.size() + 1);
        auto relStem = relMod.substr(0, relMod.size() - modExtLen);
        auto slangPath = logicalRoot + "/" + relStem + ".slang";
        loadedPrecompiled[relStem] = slangPath;
        if (li >= loadedBefore && depFiles.insert(slangPath).second) {
          dependencies.push_back(Resolver::rebase(slangPath, logicalRoot, resolver.root));
          queue.push_back(slangPath);
        }
      }
      if (!loadedPrecompiled.empty()) {
        for (const auto &p : depFiles) {
          if (p != rf && p.compare(0, logicalRoot.size() + 1, logicalRoot + "/") == 0)
            queue.push_back(p);
        }
        std::vector<std::string> imports;
        scanImportStems(*src, imports);
        size_t qi = 0;
        auto enqueueImports = [&](const std::vector<std::string> &stems) {
          for (const auto &st : stems) {
            auto it = loadedPrecompiled.find(st);
            if (it != loadedPrecompiled.end() && depFiles.insert(it->second).second) {
              dependencies.push_back(Resolver::rebase(it->second, logicalRoot, resolver.root));
              queue.push_back(it->second);
            }
          }
        };
        enqueueImports(imports);
        std::set<std::string> scanned;
        while (qi < queue.size()) {
          auto cur = queue[qi++];
          if (!scanned.insert(cur).second) continue;
          if (auto body = resolver.peek(0, cur)) {
            imports.clear();
            scanImportStems(*body, imports);
            enqueueImports(imports);
          }
        }
      }
      return true;
    };

    auto reflectProbe = [&](slang::IModule *mod, slang::IComponentType *linked,
                            const std::set<std::string> &depFiles,
                            std::string &outJson, std::string &outDecls,
                            std::string &outSurfaceReturn) -> bool {
      ComPtr<slang::IBlob> pdiag;
      auto *layout = (SlangReflection *)linked->getLayout(0, pdiag.writeRef());
      if (!layout || (pdiag && pdiag->getBufferSize()))
        return false;
      // Slang's JSON reflection erases enum identities onto int32/uint32.
      // Fall back to the AST dump whenever Inputs contains a scalar integer or
      // enum field so enums::reflect recovers exact case metadata.
      unsigned paramCount = refl.getParameterCount(layout);
      for (unsigned p = 0; p < paramCount; ++p) {
        auto *param = refl.getParameterByIndex(layout, p);
        auto *var = param ? refl.varLayoutGetVariable(param) : nullptr;
        const char *pname = var ? refl.varGetName(var) : nullptr;
        if (!pname || std::strcmp(pname, "vork_inputs") != 0)
          continue;
        auto *tl = refl.varLayoutGetTypeLayout(param);
        if (!tl) return false;
        if (refl.typeLayoutGetKind(tl) == SLANG_TYPE_KIND_CONSTANT_BUFFER)
          tl = refl.typeLayoutGetElementTypeLayout(tl);
        if (!tl) return false;
        auto *ty = refl.typeLayoutGetType(tl);
        if (!ty || refl.typeGetKind(ty) != SLANG_TYPE_KIND_STRUCT)
          return false;
        unsigned fieldCount = refl.typeGetFieldCount(ty);
        for (unsigned f = 0; f < fieldCount; ++f) {
          auto *field = refl.typeGetFieldByIndex(ty, f);
          auto *ft = field ? refl.varGetType(field) : nullptr;
          if (!ft) return false;
          auto kind = refl.typeGetKind(ft);
          if (kind == SLANG_TYPE_KIND_SCALAR) {
            auto st = refl.typeGetScalarType(ft);
            if (st == SLANG_SCALAR_TYPE_INT32 || st == SLANG_SCALAR_TYPE_UINT32)
              return false;
          } else if (kind != SLANG_TYPE_KIND_VECTOR &&
                     kind != SLANG_TYPE_KIND_MATRIX &&
                     kind != SLANG_TYPE_KIND_STRUCT &&
                     kind != SLANG_TYPE_KIND_ARRAY) {
            return false;
          }
        }
      }
      ComPtr<slang::IBlob> json;
      if (SLANG_FAILED(refl.toJson(layout, nullptr, json.writeRef())) || !json)
        return false;
      outJson.assign(static_cast<const char *>(json->getBufferPointer()),
                     json->getBufferSize());
      outDecls.clear();
      outSurfaceReturn.clear();
      for (SlangInt i = 0; i < session->getLoadedModuleCount(); ++i) {
        auto *lm = session->getLoadedModule(i);
        if (!lm) continue;
        if (lm != mod) {
          const char *fp = lm->getFilePath();
          if (!fp) continue;
          auto p = Resolver::path(fp);
          constexpr const char modExt[] = ".slang-module";
          constexpr size_t modExtLen = sizeof(modExt) - 1;
          if (p.size() > modExtLen &&
              p.compare(p.size() - modExtLen, modExtLen, modExt) == 0)
            p.erase(p.size() - 7); // ".slang-module" -> ".slang"
          if (p.find(privatePrefix) != std::string::npos || !depFiles.count(p))
            continue;
        }
        if (auto *mr = (SlangReflectionDecl *)lm->getModuleReflection()) {
          unsigned children = refl.declGetChildrenCount(mr);
          for (unsigned c = 0; c < children; ++c) {
            auto *child = refl.declGetChild(mr, c);
            if (child && refl.declGetKind(child) == SLANG_DECL_KIND_FUNC) {
              if (const char *name = refl.declGetName(child)) {
                outDecls += name;
                outDecls += '\n';
                if (lm == mod && std::strcmp(name, "surface") == 0 &&
                    refl.declCastToFunction && refl.funcGetResultType && refl.typeGetName) {
                  if (auto *fn = refl.declCastToFunction(child)) {
                    if (auto *rt = refl.funcGetResultType(fn)) {
                      if (const char *rname = refl.typeGetName(rt))
                        outSurfaceReturn = rname;
                    }
                  }
                }
              }
            }
          }
        }
      }
      return true;
    };

    // Combined @idprobe: perform identity + reflection + surface return type in one load.
    if (idProbe && inMemoryOutput) {
      if (src->find("Inputs") == std::string::npos) {
        identity = true;
      } else {
        std::string probeSrc = *src +
            "\nConstantBuffer<Inputs> vork_inputs;\n"
            "[shader(\"compute\")][numthreads(1,1,1)] void vork_entry() {}\n";
        auto suffix = std::to_string(++count);
        auto rootId = privatePrefix + "root_" + suffix;
        auto rootFile = logicalRoot + "/" + rootId + ".slang";
        ComPtr<slang::IBlob> diag;
        SlangInt loadedBefore = session->getLoadedModuleCount();
        auto *m = session->loadModuleFromSourceString(
            rootId.c_str(), rootFile.c_str(), probeSrc.c_str(), diag.writeRef());
        if (!m || (diag && diag->getBufferSize()))
          return false;
        std::vector<std::string> dependencies;
        std::set<std::string> depFiles;
        if (!collectDeps(m, rootFile, loadedBefore, dependencies, depFiles))
          return false;
        ComPtr<slang::IEntryPoint> entry;
        ComPtr<slang::IComponentType> composite, linked;
        if (SLANG_FAILED(m->findEntryPointByName(expectedEntry, entry.writeRef())))
          return false;
        slang::IComponentType *parts[] = {m, entry.get()};
        if (SLANG_FAILED(session->createCompositeComponentType(
                parts, 2, composite.writeRef(), diag.writeRef())) ||
            (diag && diag->getBufferSize()) ||
            SLANG_FAILED(composite->link(linked.writeRef(), diag.writeRef())) ||
            (diag && diag->getBufferSize()))
          return false;
        std::string jsonStr, declsStr, surfRet;
        bool hasRefl = reflectProbe(m, linked.get(), depFiles, jsonStr, declsStr, surfRet);
        if (!resolver.recordDepReads(depFiles, rootFile) ||
            resolver.privatePathReferenced)
          return false;
        if (hasRefl) {
          emit(context, 6, nullptr, jsonStr.data(), jsonStr.size());
          emit(context, 7, nullptr, declsStr.data(), declsStr.size());
          if (!surfRet.empty())
            emit(context, 10, nullptr, surfRet.data(), surfRet.size());
        }
        for (auto &p : dependencies)
          emit(context, 3, depfile.c_str(), p.data(), p.size());
        return true;
      }
    }

    auto suffix = std::to_string(++count);
    auto rootId = privatePrefix + "root_" + suffix;
    auto rootFile = logicalRoot + "/" + rootId + ".slang";
    ComPtr<slang::IBlob> diag;
    SlangInt loadedBefore = session->getLoadedModuleCount();
    auto m = session->loadModuleFromSourceString(
        rootId.c_str(), rootFile.c_str(), src->c_str(), diag.writeRef());
    if (!m || (diag && diag->getBufferSize()))
      return false;
    std::vector<std::string> dependencies;
    std::set<std::string> depFiles;
    if (!collectDeps(m, rootFile, loadedBefore, dependencies, depFiles))
      return false;
    if (!dynamicModule.empty())
      loadedDynamicModules.insert(dynamicModule);
    if (identity) {
      // Force resolution of any transitive `.slang-module` imports (e.g.
      // `blender.nodes` -> `std.openpbr_core` -> `vork_openpbr_constants`) so
      // `@identity` records the exact same resolver probes as `@probe`/codegen.
      ComPtr<slang::IComponentType> linkedId;
      if (SLANG_FAILED(m->link(linkedId.writeRef(), diag.writeRef())) ||
          (diag && diag->getBufferSize()))
        return false;
      if (!resolver.recordDepReads(depFiles, rootFile) ||
          resolver.privatePathReferenced) return false;
      for (auto &p : dependencies)
        emit(context, 3, depfile.c_str(), p.data(), p.size());
      return true;
    }
    auto succeeded = [&](SlangResult result) {
      return SLANG_SUCCEEDED(result) && (!diag || !diag->getBufferSize());
    };
    if (dual && inMemoryOutput) {
      // Emit BOTH effects probe (vork_entry -> channel 9) and surface wrapper
      // (vork_wrapper_entry -> channel 5) from this single loaded module.
      ComPtr<slang::IEntryPoint> fxEp, wrEp;
      if (SLANG_FAILED(m->findEntryPointByName(expectedEntry, fxEp.writeRef())) ||
          SLANG_FAILED(m->findEntryPointByName(wrapperEntryName, wrEp.writeRef())))
        return false;
      slang::IComponentType *fxParts[] = {m, fxEp.get()};
      ComPtr<slang::IComponentType> fxComp, fxLinked;
      if (!succeeded(session->createCompositeComponentType(
              fxParts, 2, fxComp.writeRef(), diag.writeRef())) ||
          !succeeded(fxComp->link(fxLinked.writeRef(), diag.writeRef())))
        return false;
      if (!resolver.recordDepReads(depFiles, rootFile))
        return false;
      ComPtr<slang::IBlob> fxCode;
      if (!succeeded(fxLinked->getEntryPointCode(0, 0, fxCode.writeRef(), diag.writeRef())))
        return false;
      slang::IComponentType *wrParts[] = {m, wrEp.get()};
      ComPtr<slang::IComponentType> wrComp, wrLinked;
      if (!succeeded(session->createCompositeComponentType(
              wrParts, 2, wrComp.writeRef(), diag.writeRef())) ||
          !succeeded(wrComp->link(wrLinked.writeRef(), diag.writeRef())))
        return false;
      ComPtr<slang::IBlob> wrCode;
      if (!succeeded(wrLinked->getEntryPointCode(0, 0, wrCode.writeRef(), diag.writeRef())))
        return false;
      if (resolver.privatePathReferenced)
        return false;
      emit(context, 9, nullptr, fxCode->getBufferPointer(), fxCode->getBufferSize());
      emit(context, 5, nullptr, wrCode->getBufferPointer(), wrCode->getBufferSize());
      for (auto &p : dependencies)
        emit(context, 3, depfile.c_str(), p.data(), p.size());
      return true;
    }
    ComPtr<slang::IEntryPoint> entry;
    if (SLANG_FAILED(
            m->findEntryPointByName(expectedEntry, entry.writeRef())))
      return false;
    slang::IComponentType *parts[] = {m, entry.get()};
    ComPtr<slang::IComponentType> composite, linked;
    if (!succeeded(session->createCompositeComponentType(
            parts, 2, composite.writeRef(), diag.writeRef())) ||
        !succeeded(composite->link(linked.writeRef(), diag.writeRef())))
      return false;
    if (!resolver.recordDepReads(depFiles, rootFile))
      return false;
    if (probe) {
      std::string jsonStr, declsStr, surfRet;
      if (!reflectProbe(m, linked.get(), depFiles, jsonStr, declsStr, surfRet))
        return false;
      if (resolver.privatePathReferenced)
        return false;
      if (inMemoryOutput) {
        emit(context, 6, nullptr, jsonStr.data(), jsonStr.size());
        emit(context, 7, nullptr, declsStr.data(), declsStr.size());
        if (!surfRet.empty())
          emit(context, 10, nullptr, surfRet.data(), surfRet.size());
      } else {
        std::ofstream out(std::filesystem::u8path(reflection), std::ios::binary);
        out.write(jsonStr.data(), jsonStr.size());
        out.close();
        if (!out)
          return false;
        std::ofstream declOut(std::filesystem::u8path(reflection + ".decls"), std::ios::binary);
        declOut.write(declsStr.data(), declsStr.size());
        declOut.close();
        if (!declOut)
          return false;
      }
      for (auto &p : dependencies)
        emit(context, 3, depfile.c_str(), p.data(), p.size());
      return true;
    }
    ComPtr<slang::IBlob> code;
    if (!succeeded(
            linked->getEntryPointCode(0, 0, code.writeRef(), diag.writeRef())))
      return false;
    if (resolver.privatePathReferenced)
      return false;
    if (inMemoryOutput) {
      emit(context, 5, nullptr, code->getBufferPointer(), code->getBufferSize());
    } else {
      // Match slangc's native newlines for text targets, preserving SPIR-V bytes.
      const bool text = target == "wgsl" || target == "metal";
      std::ofstream out(std::filesystem::u8path(output),
                        text ? std::ios::out : std::ios::binary);
      out.write(static_cast<const char *>(code->getBufferPointer()),
                code->getBufferSize());
      out.close();
      if (!out)
        return false;
    }
    for (auto &p : dependencies)
      emit(context, 3, depfile.c_str(), p.data(), p.size());
    return true;
  }
};

struct CheckedSlots {
  CheckedImports native, cameraEval, hitEval, effects, wrapper, identity, engine;

  int run(slang::IGlobalSession *global, const ReflectionApi &refl,
          const char *directory, const std::string &materialModule,
          int argc, const char *const *argv,
          void *context, Read read, Emit emit, bool inMemoryOutput) {
    const bool tokens = materialModule == checked_import_rules::identityMode;
    const bool idProbe = materialModule == checked_import_rules::idProbeMode;
    const bool probe = materialModule == checked_import_rules::probeMode;
    const bool dual = materialModule == checked_import_rules::dualMode;
    const bool builtinMode = tokens || idProbe || probe || dual
                          || materialModule == checked_import_rules::effectsMode
                          || materialModule == checked_import_rules::wrapperMode
                          || materialModule == checked_import_rules::engineMode;
    const char *expectedRoot = checked_import_rules::rootFilename;
    const char *expectedEntry = checked_import_rules::entryName;
    std::string dynamicModule;
    CheckedImports *importsPtr = nullptr;
    if (tokens || idProbe || probe) {
      importsPtr = &identity;
    } else if (materialModule == checked_import_rules::effectsMode || dual) {
      importsPtr = &effects;
    } else if (materialModule == checked_import_rules::wrapperMode) {
      importsPtr = &wrapper;
    } else if (materialModule == checked_import_rules::engineMode) {
      importsPtr = &engine;
    } else if (!builtinMode && argc > 0) {
      auto base = std::filesystem::u8path(argv[0]).filename();
      if (base == checked_import_rules::cameraEvalRootFilename) {
        importsPtr = &cameraEval;
        expectedRoot = checked_import_rules::cameraEvalRootFilename;
        expectedEntry = checked_import_rules::cameraEvalEntryName;
        dynamicModule = materialModule;
      } else if (base == checked_import_rules::hitEvalRootFilename) {
        importsPtr = &hitEval;
        expectedRoot = checked_import_rules::hitEvalRootFilename;
        expectedEntry = checked_import_rules::hitEvalEntryName;
        dynamicModule = materialModule;
      } else if (base == checked_import_rules::nativeRootFilename) {
        importsPtr = &native;
        expectedRoot = checked_import_rules::nativeRootFilename;
        expectedEntry = checked_import_rules::nativeEntryName;
        dynamicModule = materialModule;
      } else {
        importsPtr = &native;
      }
    } else {
      importsPtr = &native;
    }
    auto &imports = *importsPtr;
    if (imports.compile(global, refl, directory, argc, argv, tokens, probe,
                        expectedRoot, expectedEntry, dynamicModule, context,
                        read, emit, inMemoryOutput, idProbe, dual)) {
      return imports.count == 1 ? 1 : 2;
    }
    imports.session.setNull();
    imports.loadedDynamicModules.clear();
    return 0;
  }
};
} // namespace
