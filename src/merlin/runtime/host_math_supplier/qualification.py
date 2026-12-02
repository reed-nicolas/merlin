import json
import subprocess
import sys

from merlin.runtime.artifact import llvm_tool

from . import POLICY_PATH, ROOT, load_policy, sha256


def qualify_supplier(objects, out, log, *, policy_sha256, archive_sha256):
    functions = set()
    for obj in objects:
        undefined = subprocess.check_output([llvm_tool('llvm-nm'), '--undefined-only', obj], text=True)
        functions.update(line.split()[-1] for line in undefined.splitlines() if line.strip())
    if not functions:
        return [], {}

    if sha256(POLICY_PATH) != policy_sha256:
        raise ValueError('host-math policy differs from the qualified digest')
    selected = load_policy(required=functions)['functions']
    symbols = {selected[name]['symbol'] for name in functions} | {'merlin_host_check_fp_env'}
    with log.open('w') as stream:
        result = subprocess.run([sys.executable, str(ROOT / 'build.py'), '--out', str(out)],
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f'host-math supplier build failed; see {log}')

    archives = {}
    for target in ('rv64', 'x86'):
        directory = out / target
        archive = directory / 'libmerlin-host-math.a'
        record = json.loads((directory / 'build-receipt.json').read_text())
        qualified = archive_sha256[target]
        if sha256(archive) != qualified:
            raise ValueError(f'{target} host-math archive differs from the qualified digest')
        if (record['schema'] != 'merlin.host_math.build.v1'
                or record['target'] != target or record['policy_sha256'] != policy_sha256
                or not functions <= set(record['functions']) or record['archive_sha256'] != qualified):
            raise ValueError(f'{target} host-math archive differs from its build receipt')
        table = subprocess.check_output([llvm_tool('llvm-nm'), '--defined-only', '--extern-only', archive], text=True)
        exports = {fields[-1] for line in table.splitlines()
                   if len(fields := line.split()) == 3 and fields[-2] == 'T'}
        if not symbols <= exports:
            raise ValueError(f'{target} host-math archive is missing required definitions')
        archives[target] = dict(path=archive, sha256=qualified)
    if sha256(out / 'x86/libmerlin-host-math.so') != record['shared_sha256']:
        raise ValueError('native host-math library differs from its build receipt')
    return sorted(functions), archives
