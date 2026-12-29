#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
        exit(1); \
    } \
} while (0)

struct GpuDevInfo {
    int    sm_count;
    int    cc_major;
    int    cc_minor;
    size_t vram_bytes;
};

inline const GpuDevInfo& gpu_dev_info() {
    static GpuDevInfo info = []() {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, dev);
        return GpuDevInfo{
            p.multiProcessorCount > 0 ? p.multiProcessorCount : 40,
            p.major,
            p.minor,
            p.totalGlobalMem
        };
    }();
    return info;
}

template <typename KernelT>
inline void gpu_prefer_max_l1(KernelT kernel) {
    if (gpu_dev_info().cc_major >= 7) {
        cudaFuncSetAttribute((const void*)kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxL1);
    }
}

// ============================================================
// Architecture Selection
// ============================================================
enum GpuArchMode : int {
    ARCH_A_TU_THREAD    = 0, // 1 TU per CUDA thread (naive SIMT baseline)
    ARCH_B_TU_WARP      = 1, // 1 TU per CUDA warp (warp-cooperative lex + sym)
    ARCH_C_FUNC_DIRECT  = 2, // Data-Parallel DFA Lexer + Structural Index + Length-Sorted 1-Thread-per-Func Direct Codegen
    ARCH_D_IR_PIPELINE  = 3, // Data-Parallel Frontend + Multi-Kernel IR (Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lower, Parallel ELF)
};

// Codegen / ABI compile flags (passed via CLI -> TuEnv::compile_flags)
enum CompileFlags : uint32_t {
    CF_NONE          = 0,
    CF_KERNEL_MODEL  = 1u << 0, // -mcmodel=kernel / -fno-PIE: direct RIP-rel PC32 (no GOTPCREL)
    CF_NO_SSE        = 1u << 1, // -mno-sse / -mno-sse2: never save XMM regs in variadic prologues!
    CF_UNSIGNED_CHAR = 1u << 2, // -funsigned-char: plain `char` is unsigned
};

// ============================================================
// Device utility functions
// ============================================================
__host__ __device__ __forceinline__ uint64_t fnv1a_hash(const char* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

__host__ __device__ __forceinline__ bool dev_streq(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    if (alen != blen) return false;
    for (uint32_t i = 0; i < alen; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__host__ __device__ __forceinline__ bool dev_streq_cstr(const char* a, uint32_t alen, const char* cstr) {
    uint32_t i = 0;
    for (; i < alen; i++) {
        if (cstr[i] == '\0' || a[i] != cstr[i]) return false;
    }
    return cstr[i] == '\0';
}

__host__ __device__ __forceinline__ uint32_t dev_strlen(const char* s) {
    uint32_t n = 0;
    while (s[n]) n++;
    return n;
}

__host__ __device__ __forceinline__ bool is_ident_start_ch(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}

__host__ __device__ __forceinline__ bool is_ident_cont_ch(unsigned char c) {
    return is_ident_start_ch(c) || (c >= '0' && c <= '9');
}

__host__ __device__ __forceinline__ bool is_digit_ch(unsigned char c) {
    return (c >= '0' && c <= '9');
}

__host__ __device__ __forceinline__ bool is_xdigit_ch(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

__host__ __device__ __forceinline__ bool is_space_ch(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

__host__ __device__ __forceinline__ int decode_escape_char(const char* s, uint32_t& i, uint32_t end) {
    if (i >= end) return 0;
    char c = s[i++];
    switch (c) {
        case 'a': return '\a';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'v': return '\v';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"': return '"';
        case '?': return '?';
        case 'e': return 27;
        case 'x': {
            int val = 0;
            while (i < end && is_xdigit_ch((unsigned char)s[i])) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | (s[i++] - '0');
                }
                return val;
            }
            return (unsigned char)c;
    }
}

// ============================================================
// Token Kinds (C99 + essential glibc/GNU compatibility tokens)
// ============================================================
#include "token_kind.cuh"

// Token flags
enum TokFlags : uint16_t {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5,
    TF_HEX      = 1 << 6,
};

// ============================================================
// GPU-Resident Virtual File System (VFS)
// ============================================================
struct VfsFileEntry {
    uint32_t path_off;      // offset in vfs_paths
    uint32_t path_len;
    uint32_t dir_off;       // parent directory offset in vfs_paths
    uint32_t dir_len;
    uint32_t data_off;      // offset in vfs_data (NUL-terminated)
    uint32_t data_len;
    uint64_t path_hash;     // hash of canonical path
    int32_t  include_dir_id;// which -I index it came from (-1 if local)
    uint64_t guard_hash;    // 0 if no simple #ifndef GUARD, else FNV-1a of GUARD macro
    uint32_t guard_off;     // offset in vfs_paths
    uint32_t guard_len;
};

struct VfsLookupSlot {
    uint64_t key_hash;      // hash of lookup key (full path or "dir_idx:rel_path")
    uint32_t key_off;       // offset in vfs_keys
    uint32_t key_len;
    int32_t  file_id;       // -1 if empty
};

struct GpuVfs {
    char*          d_data;          // all unique file contents concatenated
    uint32_t       data_size;
    char*          d_paths;         // all file paths
    uint32_t       paths_size;
    VfsFileEntry*  d_files;
    uint32_t       num_files;

    // Open-addressing hash table mapping canonical path -> file_id
    VfsLookupSlot* d_hash;
    char*          d_keys;
    uint32_t       hash_cap;        // power of 2

    // Search paths (in priority order: -I dirs, builtin include/, /usr/include/x86_64-linux-gnu, /usr/include)
    uint32_t*      d_inc_off;
    uint32_t*      d_inc_len;
    uint32_t       num_inc_dirs;

    // CLI -D predefined macros buffer (already formatted as "#define NAME VAL\n")
    char*          d_predefs;
    uint32_t       predefs_len;

    // CLI -include forced header file IDs (processed before every TU)
    int32_t        force_inc_fids[8];
    uint32_t       num_force_inc;
};

// ============================================================
// Translation Unit (TU) Descriptor & SoA Token Stream
// ============================================================
struct TuDesc {
    uint32_t tu_id;
    int32_t  vfs_file_id;
    uint32_t pp_off;        // offset in d_pp_buf
    uint32_t pp_len;        // preprocessed byte length
    uint32_t tok_start;     // start index in global SoA token arrays
    uint32_t tok_count;     // number of tokens in this TU (including trailing TK_EOF)
    uint32_t func_start;    // start index in global function job list
    uint32_t func_count;    // number of defined functions in this TU
    int32_t  error_code;    // 0 if ok
    uint32_t error_line;
    char     error_msg[128];
};

struct TokenStreamSoA {
    char*     d_src;        // contiguous preprocessed source buffer for all TUs
    uint32_t  src_size;
    uint32_t  src_cap;
    uint8_t*  d_kind;       // [total_tokens]
    uint32_t* d_off;        // [total_tokens] byte offset in d_src
    uint32_t* d_len;        // [total_tokens] byte length
    uint64_t* d_val;        // [total_tokens] hash / int val / double bits
    uint16_t* d_flags;      // [total_tokens]
    uint32_t* d_match;      // [total_tokens] matching brace/paren/bracket index (UINT32_MAX if none)
    int32_t*  d_depth;      // [total_tokens] brace depth
    uint32_t* d_line;       // [total_tokens] line number within TU
    uint32_t  total_tokens;
    uint32_t  cap_tokens;
};

// ============================================================
// Function Compilation Job (Phase 3 -> Phase 4/5)
// ============================================================
struct FuncJob {
    uint32_t tu_id;
    uint32_t sym_id;        // symbol index in TU's symbol table
    uint32_t type_id;       // function TypeId in TU's type pool
    uint32_t body_start;    // global token index of '{'
    uint32_t body_end;      // global token index of matching '}'
    uint32_t tok_len;       // body_end - body_start + 1 (used for length-sorted scheduling!)
    uint32_t code_off;      // byte offset in function code arena
    uint32_t code_len;      // generated x86-64 machine code bytes
    uint32_t reloc_off;     // start index in reloc arena
    uint32_t reloc_count;   // number of relocations emitted
    uint32_t text_sec_off;  // final offset inside TU's .text section (after prefix sum)
    int32_t  error_code;
    uint32_t func_flags;    // bit 0: static inline candidate for dead-function elimination
};

// ============================================================
// Per-Stage Timing Profile
// ============================================================
struct CompileProfile {
    double host_vfs_ms;
    double h2d_ms;
    double gpu_preprocess_ms;
    double gpu_lex_dfa_ms;
    double gpu_lex_tok_ms;
    double gpu_struct_idx_ms;
    double gpu_decl_pass_ms;
    double gpu_func_sort_ms;
    double gpu_func_parse_ir_ms;   // Arch D stage 1 (or Arch C combined codegen)
    double gpu_ir_opt_regalloc_ms; // Arch D stage 2
    double gpu_x86_lower_ms;       // Arch D stage 3
    double gpu_elf_build_ms;
    double d2h_ms;
    double host_write_ms;
    double total_wall_ms;
    uint32_t total_tus;
    uint32_t total_funcs;
    uint32_t total_tokens;
    uint64_t total_pp_bytes;
    uint64_t total_code_bytes;
};

// ============================================================
// Shared 9-State Lexical DFA Monoid (used by Preprocessor & Lexer)
// ============================================================
enum LexDfaState : uint8_t {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8
};

static constexpr uint64_t DFA_IDENTITY = 0x0876543210ULL;

__device__ __forceinline__ uint64_t dfa_pack(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8)
{
    return (s0) | (s1<<4) | (s2<<8) | (s3<<12) | (s4<<16) | (s5<<20) | (s6<<24) | (s7<<28) | (s8<<32);
}

__device__ __forceinline__ uint64_t dfa_char_trans(unsigned char c) {
    switch (c) {
        case '/':  return dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR, S_LCOM, S_CODE);
        case '*':  return dfa_pack(S_CODE,  S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR, S_BCOM, S_BSTAR);
        case '"':  return dfa_pack(S_STR,   S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR, S_STR,  S_BCOM);
        case '\'': return dfa_pack(S_CHR,   S_LCOM, S_BCOM, S_STR,  S_STR, S_CODE, S_CHR, S_CHR, S_BCOM);
        case '\\': return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR, S_CODE, S_BCOM);
        case '\n': return dfa_pack(S_CODE,  S_CODE, S_BCOM, S_CODE, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
        case '\0': return dfa_pack(S_CODE,  S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE);
        default:   return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR,  S_STR, S_CHR,  S_CHR, S_CODE, S_BCOM);
    }
}

struct DfaComposeOp {
    __device__ __forceinline__ uint64_t operator()(const uint64_t& f, const uint64_t& g) const {
        uint64_t r = 0;
        #pragma unroll
        for (int s = 0; s < 9; s++) {
            uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFULL);
            uint64_t dst = (g >> (mid * 4)) & 0xFULL;
            r |= (dst << (s * 4));
        }
        return r;
    }
};

__device__ __forceinline__ uint8_t dfa_apply(uint64_t f, uint8_t st) {
    return (uint8_t)((f >> (st * 4)) & 0xFULL);
}
