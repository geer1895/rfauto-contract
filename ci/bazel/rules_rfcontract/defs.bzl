"""Bazel Starlark rule wrapping rfauto-contract CLI (exit codes 0/1/2/3 preserved)."""

def _rf_contract_test_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    out_dir = "rf_reports_" + ctx.label.name
    content = "\n".join([
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        'CLI="${RFCONTRACT_CLI:-rfauto-contract}"',
        'echo "Using CLI: ${CLI}"',
        '"${CLI}" check "' + ctx.file.contract.short_path + '" --format cli,json --out-dir "' + out_dir + '"',
        'rc=$?',
        'if [ "$rc" -eq 2 ]; then echo "HARD_VIOLATION (exit 2)" >&2; exit 2; fi',
        'if [ "$rc" -eq 1 ]; then echo "FAIL (exit 1)" >&2; exit 1; fi',
        'if [ "$rc" -ne 0 ]; then echo "ERROR (exit $rc)" >&2; exit 3; fi',
        "exit 0",
    ]) + "\n"
    ctx.actions.write(output = script, content = content, is_executable = True)
    runfiles = ctx.runfiles(files = [ctx.file.contract] + ctx.files.data)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

rf_contract_test = rule(
    implementation = _rf_contract_test_impl,
    test = True,
    attrs = {
        "contract": attr.label(allow_single_file = [".yaml", ".yml"], mandatory = True),
        "data": attr.label_list(allow_files = True),
    },
)
