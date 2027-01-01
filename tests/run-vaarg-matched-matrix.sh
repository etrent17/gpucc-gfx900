#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# gfx900 va_arg parser fault — MATCHED control matrix (refined regression test)
#
# Why this replaces tests/run-step1-loop-context.sh:
#   The four step1-*.c fixtures were NOT matched. step1-straight.c contained
#   TWO va_arg statements while step1-while/if/for contained ONE, and its block
#   structure differed too. So the observed "straight 1/5 vs while 5/5" result
#   confounds
#       (a) presence of a loop, with
#       (b) the number of va_arg statements / body shape,
#   and it never included a bare-block control at all. No conclusion about
#   loop context can be drawn from it.
#
# This harness enforces a 3-axis matched design:
#   axis 1  construct : flat | if | while | for | do
#   axis 2  count     : 1 | 2   (va_arg statements per body)
#   axis 3  mode      : jobdebug (serialized per-job <<<1,32>>>)
#                       main     (real multi-worker grid)
#
# Every fixture in a row differs ONLY in the wrapper line(s). The harness
# PROVES this at runtime: it strips wrapper + signature lines using HARD-CODED
# patterns (deliberately not derived from the generator, so a wrapper that
# silently injects an extra statement cannot hide from the check), requires
# exactly STRIP_EXPECT strippable lines per fixture, and then requires every
# construct to collapse to byte-identical text against the flat case.
# Any violation aborts with exit 2 before a single run is measured.
#
# Each body contains exactly <count> occurrences of `va_arg(ap, int);` and
# nothing else. All constructs use only the parameter `n` (no extra local), so
# no construct contributes a declaration the others lack.
#
# Usage (on the gfx900 host, as root — /dev/kfd is root:root 660):
#   bash tests/run-vaarg-matched-matrix.sh
#   ROUNDS=8 bash tests/run-vaarg-matched-matrix.sh
#   MODES=jobdebug ROUNDS=5 bash tests/run-vaarg-matched-matrix.sh
#   GPUCC_BIN=/path/to/gpucc-gfx900 bash tests/run-vaarg-matched-matrix.sh
#
# Exit: 0 = no faults anywhere, 1 = at least one fault, 2 = harness/setup error
# ---------------------------------------------------------------------------
set -uo pipefail

# '+safe.directory=*' so this also works when the checkout is root-owned but the
# invoking user is not (plain 'git rev-parse' fails on dubious ownership).
GIT="git -c safe.directory=*"
repo=$($GIT rev-parse --show-toplevel 2>/dev/null) || { echo "not a git repo: $PWD" >&2; exit 2; }
cd "$repo" || exit 2

bin=${GPUCC_BIN:-$repo/build/gpucc-gfx900}
[[ -x $bin ]] || { echo "GPUCC_BIN must name an executable compiler: $bin" >&2; exit 2; }
bin=$(readlink -f "$bin")

rounds=${ROUNDS:-5}
modes=${MODES:-"jobdebug main"}
constructs=${CONSTRUCTS:-"flat if while for do"}
counts=${COUNTS:-"1 2"}
# Geometry: handoff trap #7 — GPUCC_PARSE_SINGLE_WORKER (grid 1) does not fault,
# GPUCC_PARSE_SINGLE_WARP (bdim 32, grid>1) does. Default to SINGLE_WARP for
# main-path reproduction; set SINGLE_WARP=0 to leave geometry at its default.
single_warp=${SINGLE_WARP:-1}
run_timeout=${TIMEOUT:-600}
with_profile=${PROFILE:-1}

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out=logs/vaarg-matched-matrix-$stamp.$$
mkdir -p "$out/fixtures" || exit 2
chmod 755 "$out" "$out/fixtures"

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='; $GIT branch --show-current 2>/dev/null || echo unknown
    printf 'head=';   $GIT rev-parse HEAD 2>/dev/null || echo unknown
    printf 'invoked_as='; id -un 2>/dev/null || echo unknown
    printf 'kfd='; [[ -e /dev/kfd ]] && echo present || echo MISSING
    printf 'compiler=%s\n' "$bin"
    printf 'compiler_sha256='; sha256sum "$bin"
    printf 'rounds=%s modes=%s constructs=%s counts=%s\n' "$rounds" "$modes" "$constructs" "$counts"
    printf 'single_warp=%s timeout=%ss profile=%s\n' "$single_warp" "$run_timeout" "$with_profile"
} >"$out/manifest.txt"

if ! grep -aFq '[PARSE-JOB] begin' "$bin"; then
    printf 'Binary lacks the serialized job diagnostic ([PARSE-JOB] begin): %s\n' "$bin" | tee -a "$out/manifest.txt"
    exit 2
fi

# ---------------------------------------------------------------------------
# Fixture generation
# ---------------------------------------------------------------------------
body_stmts() { local c=$1 i; for ((i = 0; i < c; i++)); do printf '        va_arg(ap, int);\n'; done; }

wrapper_open() {
    case $1 in
        flat)  printf '    {\n' ;;
        if)    printf '    if (n) {\n' ;;
        while) printf '    while (n-- > 0) {\n' ;;
        for)   printf '    for (; n > 0; n--) {\n' ;;
        do)    printf '    do {\n' ;;
        *) return 1 ;;
    esac
}
wrapper_close() {
    case $1 in
        flat)  printf '    }\n' ;;
        if)    printf '    }\n' ;;
        while) printf '    }\n' ;;
        for)   printf '    }\n' ;;
        do)    printf '    } while (n-- > 1);\n' ;;
        *) return 1 ;;
    esac
}

gen_fixture() { # $1=construct $2=count  -> stdout
    local ctor=$1 cnt=$2
    printf '#include <stdarg.h>\n'
    printf 'int vaarg_%s_%s(int n, ...) {\n' "$ctor" "$cnt"
    printf '    va_list ap;\n'
    printf '    va_start(ap, n);\n'
    wrapper_open "$ctor" || return 1
    body_stmts "$cnt"
    wrapper_close "$ctor" || return 1
    printf '    va_end(ap);\n'
    printf '    return n;\n'
    printf '}\n'
    printf 'int main(void) { return 0; }\n'
}

# Canonical form: strip the wrapper line(s) and the signature line so that
# every construct, for a given count, must collapse to byte-identical text.
#
# IMPORTANT: these strip patterns are HARD-CODED and deliberately do NOT reuse
# wrapper_open/wrapper_close. If they were derived from the generator, a
# generator that silently injected an extra statement into one wrapper would
# also have that statement stripped, the diff would pass, and the matching
# proof would be worthless. The exact removed-line count (STRIP_EXPECT) turns
# "the wrapper emitted something unexpected" into a hard failure.
STRIP_RE='^    \{$|^    if \(n\) \{$|^    while \(n-- > 0\) \{$|^    for \(; n > 0; n--\) \{$|^    do \{$|^    \}$|^    \} while \(n-- > 1\);$|^int vaarg_'
# Every construct must contribute exactly: 1 open line + 1 close line, plus
# 1 signature line = 3 stripped lines. (do-while's close is still one physical
# line: "    } while (n-- > 1);")
STRIP_EXPECT=3

canonicalise() { # $1=file -> stdout: fixture minus wrapper + signature
    grep -vE "$STRIP_RE" "$1"
}
stripped_count() { # $1=file
    grep -cE "$STRIP_RE" "$1"
}

echo "== generating matched fixtures =="
for cnt in $counts; do
    for ctor in $constructs; do
        f="$out/fixtures/vaarg_${ctor}_${cnt}.c"
        gen_fixture "$ctor" "$cnt" >"$f" || { echo "gen failed: $ctor/$cnt" >&2; exit 2; }
        n=$(grep -c 'va_arg(ap, int);' "$f")
        if [[ $n != "$cnt" ]]; then
            echo "FIXTURE MISMATCH: $f has $n va_arg statements, expected $cnt" >&2
            exit 2
        fi
    done
done

echo "== verifying fixtures are matched =="
for cnt in $counts; do
    for ctor in $constructs; do
        f="$out/fixtures/vaarg_${ctor}_${cnt}.c"
        got=$(stripped_count "$f")
        if [[ $got != "$STRIP_EXPECT" ]]; then
            echo "WRAPPER VIOLATION: construct '$ctor' count $cnt contributed $got strippable lines, expected $STRIP_EXPECT." >&2
            echo "The wrapper emitted something outside the agreed open/close/signature shape:" >&2
            grep -nE "$STRIP_RE" "$f" >&2
            exit 2
        fi
    done

    ref="$out/fixtures/.canon_flat_${cnt}"
    canonicalise "$out/fixtures/vaarg_flat_${cnt}.c" >"$ref"
    for ctor in $constructs; do
        [[ $ctor == flat ]] && continue
        cur="$out/fixtures/.canon_${ctor}_${cnt}"
        canonicalise "$out/fixtures/vaarg_${ctor}_${cnt}.c" >"$cur"
        if ! diff -q "$ref" "$cur" >/dev/null; then
            echo "MATCHING VIOLATION: construct '$ctor' count $cnt differs from 'flat' outside the wrapper:" >&2
            diff "$ref" "$cur" >&2
            exit 2
        fi
        rm -f "$cur"
    done
    rm -f "$ref"
done
echo "   all constructs matched for count 1 and 2 (3 strippable lines each)"
{
    printf '\n# matching proof: every construct, per count, collapses to:\n'
    for cnt in $counts; do
        printf '# count=%s\n' "$cnt"
        canonicalise "$out/fixtures/vaarg_flat_${cnt}.c"
    done
} >>"$out/manifest.txt"

# ---------------------------------------------------------------------------
# Run matrix
# ---------------------------------------------------------------------------
fail=0
printf '\n# per-run records\n' >>"$out/manifest.txt"

for mode in $modes; do
    case $mode in
        jobdebug) dbg_env=(GPUCC_PARSE_JOB_DEBUG=1) ;;
        main)     dbg_env=() ;;
        *) echo "unknown mode: $mode" >&2; exit 2 ;;
    esac

    for round in $(seq 1 "$rounds"); do
        for cnt in $counts; do
            for ctor in $constructs; do
                f="$out/fixtures/vaarg_${ctor}_${cnt}.c"
                prefix="$out/${mode}-r${round}-${ctor}-n${cnt}"

                ulimit -c 0 2>/dev/null || true
                tune=(GPUCC_TRACE=1)
                [[ $single_warp == 1 ]] && tune+=(GPUCC_PARSE_SINGLE_WARP=1)
                prof_args=()
                [[ $with_profile == 1 ]] && prof_args+=(--profile)
                env \
                    -u GPUCC_PARSE_DIRECT_JID \
                    -u GPUCC_PARSE_PHASE1_JID \
                    -u GPUCC_PARSE_SCHED_DEBUG \
                    -u GPUCC_PARSE_SINGLE_WORKER \
                    -u GPUCC_PARSE_SERIALIZE_FUNCS \
                    -u GPUCC_PARSE_SERIALIZE_BULK \
                    -u GPUCC_PARSE_BULK_WORKER \
                    -u GPUCC_PARSE_BULK_LIMIT \
                    -u GPUCC_PARSE_DISABLE_SOLO_QUEUE \
                    ${dbg_env[@]+"${dbg_env[@]}"} \
                    "${tune[@]}" \
                    timeout "${run_timeout}s" "$bin" "$f" -o "$prefix.out" \
                        ${prof_args[@]+"${prof_args[@]}"} >"$prefix.log" 2>&1
                rc=$?

                fault=no; began=n/a; complete=n/a
                grep -Eq 'Memory Fault|\[GPU ERROR\]' "$prefix.log" && fault=yes
                if [[ $mode == jobdebug ]]; then
                    began=no; complete=no
                    grep -Eq "\\[PARSE-JOB\\] begin .* name=vaarg_${ctor}_${cnt} " "$prefix.log" && began=yes
                    grep -Fq '[PARSE-JOB] serialized dispatch complete jobs=' "$prefix.log" && complete=yes
                fi
                nonempty=no; [[ -s $prefix.out ]] && nonempty=yes

                printf '%s r%s n%s ctor=%-5s rc=%-3s began=%-3s complete=%-3s gpu_fault=%-3s out=%s\n' \
                    "$mode" "$round" "$cnt" "$ctor" "$rc" "$began" "$complete" "$fault" "$nonempty" \
                    | tee -a "$out/manifest.txt"

                [[ $fault == yes ]] && fail=1
            done
        done
    done
done

# ---------------------------------------------------------------------------
# Tally
# ---------------------------------------------------------------------------
# Build the tally in a separate file first: appending to manifest.txt while
# grepping it in the same pipeline can inflate the counts.
tally=$out/tally.txt
{
    printf '# tally: faults / runs per cell\n'
    printf '%-9s %-3s %-6s %s\n' "mode" "n" "ctor" "faults/runs"
    for mode in $modes; do
        for cnt in $counts; do
            for ctor in $constructs; do
                runs=$(grep -c "^${mode} r[0-9]* n${cnt} ctor=${ctor} " "$out/manifest.txt")
                flt=$(grep -c "^${mode} r[0-9]* n${cnt} ctor=${ctor} .*gpu_fault=yes" "$out/manifest.txt")
                printf '%-9s %-3s %-6s %s/%s\n' "$mode" "$cnt" "$ctor" "$flt" "$runs"
            done
        done
    done
} >"$tally"
cat "$tally"
printf '\n' >>"$out/manifest.txt"
cat "$tally" >>"$out/manifest.txt"

chmod -R a+rX "$out"
printf '\nEvidence: %s\n' "$out"
exit "$fail"
