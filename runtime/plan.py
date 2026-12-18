"""Print a role-specific command for an already prepared build 933 sandbox."""
import argparse
import hashlib
import ipaddress
import shlex
from pathlib import Path

HASHES = {
    'front': '30568eb2f1bdfee9f41a65cb1ec02413da1ae5d3c65d285e472aefdb2d8009ec',
    'hub': 'd5f6a360e69eac257a4237094d041a17b140c43c24e1f081c8f49133a55102ac',
    'peer': 'f21363d77c5eada49f6cd5e95cf5553225d8d7526d50a832a1e342cc65cf8b0c',
}


def plan(role, hub):
    hub = str(ipaddress.IPv4Address(hub))
    flags = ['window602', 'window609', 'six613']
    if role != 'hub':
        flags.append('pulse655')
    flags.extend(['packed315', 'pad892'] if role == 'front' else ['ready885'])
    env = ['WM_MAP_DRAFT=1', 'WM_BIG_PROMPT=1', 'STRIX_DS41_PREFILL_SLABS=1',
           'STRIX_DS41_PACKS=0', 'STRIX_DS41_NATIVE_FP8=./wm-fp8',
           'STRIX_DS41_NATIVE_FP8_SITES=all', 'STRIX_DS41_EXPERT_TP=0',
           'STRIX_DS41_PREPARED_LOAD=0', 'WM_FINAL58=1', 'SHARED872=1',
           'STRIX_DIST_SPIN_US=2500', 'PACK599=1', 'MAP566=1',
           'MAP632=1' if role == 'front' else 'MAP631=1',
           'REDUCE630=1', 'TRANSPOSE640=1', 'TRANSPOSE642=1']
    args = ['./cut933', 'weights/WARMIND-1214.gguf']
    if role == 'front':
        args += ['--backend', 'hip', '--layers', '11', '--stage-connect', hub + ':50851',
                 '--stage-token-file', 'stage.token', '--http', '127.0.0.1:18124',
                 '--http-sampling', 'greedy', '--context', '262144', '--max-positions',
                 '262144', '--default-max-tokens', '2048', '--model-id', 'Warmind-1214-Native-Strix-3']
    else:
        args += ['--role', 'pipeline-stage', '--stage-peer-chunk', '524288']
        if role == 'hub':
            args += ['--stage-peer-thread', '--stage-timeline', './timeline933.csv']
        args += ['--first-layer', '11', '--layers', '40', '--rank', '0' if role == 'hub' else '1',
                 '--transport', 'tcp-listen:50852' if role == 'hub' else 'tcp-connect:' + hub + ':50852',
                 '--stage-listen', hub + ':50851', '--stage-token-file', 'stage.token',
                 '--max-positions', '262144', '--stage-timeout', '86400', '--connect-timeout', '86400',
                 '--stage-dspark', 'weights/WARMIND-1214-DSpark.gguf', '--stage-dspark-vocab',
                 'auto:weights/vocab', '--stage-dspark-placement', 'rank0', '--stage-dspark-policy',
                 'fixed:4', '--engram-direct', '--tp-attention', '--no-gather']
    return flags, env, args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=HASHES)
    p.add_argument('hub', help='IPv4 address on the hub facing this peer. On the hub use its front-facing address.')
    p.add_argument('--check-engine', action='store_true', help='Verify the local cut933 binary against the original')
    a = p.parse_args()
    flags, env, args = plan(a.role, a.hub)
    if a.check_engine:
        with Path('cut933').open('rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != HASHES[a.role]:
                p.error('Engine differs from the measured binary for this role')
    print('# Original binary SHA-256', HASHES[a.role])
    print('# Additional marker files during benchmark', *flags)
    print('env ' + shlex.join(env + args))


if __name__ == '__main__':
    main()
