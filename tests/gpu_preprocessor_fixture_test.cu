#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

struct FixtureCase {
    const char* name;
    const char* source;
    std::vector<const char*> required;
    std::vector<const char*> forbidden;
};

static bool contains(const std::string& s, const char* x) {
    return s.find(x) != std::string::npos;
}

static bool run_fixture(const FixtureCase& tc, unsigned index) {
    namespace rt = gpu_runtime;
    const std::string path =
        "/tmp/gpucc-gfx900-pp-fixture-" + std::to_string(index) + ".c";

    {
        std::ofstream f(path);
        if (!f) {
            std::fprintf(stderr, "FAIL: %s: could not create fixture\n", tc.name);
            return false;
        }
        f << tc.source;
    }

    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto fids = builder.build_and_upload({path}, {}, "", {}, vfs, {}, true);
    if (fids.size() != 1) {
        std::fprintf(stderr, "FAIL: %s: VFS upload returned %zu file ids\n",
                     tc.name, fids.size());
        HostVfsBuilder::free_gpu(vfs);
        pp_release_cache();
        return false;
    }

    TuDesc htu{};
    htu.tu_id = 0;
    htu.vfs_file_id = fids[0];

    TuDesc* dtu = nullptr;
    GPU_CHECK(rt::allocate(&dtu, sizeof(htu)));
    GPU_CHECK(rt::copy(dtu, &htu, sizeof(htu), rt::host_to_device));

    TokenStreamSoA ts{};
    double ms = 0;
    run_gpu_preprocessor(vfs, dtu, 1, ts, ms, false, nullptr);
    GPU_CHECK(rt::copy(&htu, dtu, sizeof(htu), rt::device_to_host));

    bool ok = true;
    std::string text;
    if (htu.error_code != 0 || htu.pp_len == 0 ||
        htu.pp_off + htu.pp_len > ts.src_size) {
        std::fprintf(stderr,
                     "FAIL: %s: metadata err=%d off=%u len=%u total=%u\n",
                     tc.name, htu.error_code, htu.pp_off, htu.pp_len, ts.src_size);
        ok = false;
    } else {
        std::vector<char> out(htu.pp_len + 1, 0);
        GPU_CHECK(rt::copy(out.data(), ts.d_src + htu.pp_off, htu.pp_len,
                           rt::device_to_host));
        text.assign(out.data(), htu.pp_len);

        for (const char* expected : tc.required) {
            if (!contains(text, expected)) {
                std::fprintf(stderr, "FAIL: %s: missing expected text: %s\n",
                             tc.name, expected);
                ok = false;
            }
        }
        for (const char* unexpected : tc.forbidden) {
            if (contains(text, unexpected)) {
                std::fprintf(stderr, "FAIL: %s: found forbidden text: %s\n",
                             tc.name, unexpected);
                ok = false;
            }
        }
    }

    if (!ok && !text.empty()) {
        std::fprintf(stderr, "PREPROCESSED %s BEGIN\n%.*s\nPREPROCESSED %s END\n",
                     tc.name, (int)text.size(), text.data(), tc.name);
    }

    if (ts.d_src) GPU_CHECK(rt::release(ts.d_src));
    GPU_CHECK(rt::release(dtu));
    HostVfsBuilder::free_gpu(vfs);
    pp_release_cache();

    if (ok) {
        std::printf("PASS: %s, %u bytes, %.3f ms\n", tc.name, htu.pp_len, ms);
    }
    return ok;
}

int main() {
    namespace rt = gpu_runtime;
    GPU_CHECK(rt::set_device(0));

    const std::vector<FixtureCase> cases = {
        {
            "object-like macro",
            "#define OBJ_VALUE 42\n"
            "int object_result = OBJ_VALUE;\n",
            {"int object_result", "42"},
            {"OBJ_VALUE", "#define"}
        },
        {
            "function-like macro",
            "#define ADD(a,b) ((a) + (b))\n"
            "int function_result = ADD(20, 22);\n",
            {"int function_result", "20", "22"},
            {"ADD(", "#define"}
        },
        {
            "nested macro expansion",
            "#define INNER_VALUE 21\n"
            "#define DOUBLE_VALUE(x) ((x) * 2)\n"
            "#define OUTER_VALUE DOUBLE_VALUE(INNER_VALUE)\n"
            "int nested_result = OUTER_VALUE;\n",
            {"int nested_result", "21", "2"},
            {"INNER_VALUE", "DOUBLE_VALUE", "OUTER_VALUE", "#define"}
        },
        {
            "#if",
            "#define IF_VALUE 7\n"
            "#if IF_VALUE == 7\n"
            "int if_result = 1;\n"
            "#else\n"
            "int if_wrong = 1;\n"
            "#endif\n",
            {"int if_result"},
            {"if_wrong", "#if", "#else", "#endif"}
        },
        {
            "#ifdef",
            "#define FEATURE_ON 1\n"
            "#ifdef FEATURE_ON\n"
            "int ifdef_result = 1;\n"
            "#else\n"
            "int ifdef_wrong = 1;\n"
            "#endif\n",
            {"int ifdef_result"},
            {"ifdef_wrong", "FEATURE_ON", "#ifdef"}
        },
        {
            "#ifndef",
            "#ifndef FEATURE_MISSING\n"
            "int ifndef_result = 1;\n"
            "#else\n"
            "int ifndef_wrong = 1;\n"
            "#endif\n",
            {"int ifndef_result"},
            {"ifndef_wrong", "#ifndef"}
        },
        {
            "defined()",
            "#define DEFINED_FEATURE 1\n"
            "#if defined(DEFINED_FEATURE)\n"
            "int defined_result = 1;\n"
            "#else\n"
            "int defined_wrong = 1;\n"
            "#endif\n",
            {"int defined_result"},
            {"defined_wrong", "DEFINED_FEATURE", "defined("}
        },
        {
            "#elif",
            "#define ELIF_VALUE 2\n"
            "#if ELIF_VALUE == 1\n"
            "int elif_wrong_first = 1;\n"
            "#elif ELIF_VALUE == 2\n"
            "int elif_result = 1;\n"
            "#else\n"
            "int elif_wrong_last = 1;\n"
            "#endif\n",
            {"int elif_result"},
            {"elif_wrong_first", "elif_wrong_last", "#elif"}
        },
        {
            "#undef",
            "#define TEMP_FEATURE 1\n"
            "#undef TEMP_FEATURE\n"
            "#ifdef TEMP_FEATURE\n"
            "int undef_wrong = 1;\n"
            "#else\n"
            "int undef_result = 1;\n"
            "#endif\n",
            {"int undef_result"},
            {"undef_wrong", "TEMP_FEATURE", "#undef"}
        },
        {
            "macro redefinition",
            "#define REDEF_VALUE 11\n"
            "#undef REDEF_VALUE\n"
            "#define REDEF_VALUE 22\n"
            "int redefine_result = REDEF_VALUE;\n",
            {"int redefine_result", "22"},
            {"REDEF_VALUE", "11", "#define", "#undef"}
        }
    };

    unsigned passed = 0;
    for (unsigned i = 0; i < cases.size(); ++i) {
        if (!run_fixture(cases[i], i)) {
            std::fprintf(stderr, "Stage 3.5e-A stopped after %u/%zu passing cases\n",
                         passed, cases.size());
            return 4;
        }
        ++passed;
    }

    std::printf("PASS: Stage 3.5e-A core preprocessor fixtures (%u/%zu)\n",
                passed, cases.size());
    return 0;
}
