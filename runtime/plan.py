"""Print a role-specific command for an already prepared build 933, 994 or 1132 sandbox."""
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


HASHES994 = {
    'front': '53f22344a96a1d9ab1f3b02c6736b024af70e9a2103941fa3a834f1f0444e43a',
    'hub': '887941c65cff6b7ced5dbea70cd6f4a471bde2fba539b037691c363cb04ed24f',
    'peer': '0f0b8dcf98d1761013abf3e38fd9cf12e08b827f991de303be7c3b916959e64a',
}
HASHES1132 = {
    'front': '0ed0a2ef2289fdcde0e049ee205649b3734ed9b52358e78d6f5a351c25847ec5',
    'hub': '107d4e0ade786c388f6b88b35943e625a06bf8ec4dc181c79282046a3b6a470a',
    'peer': '96d3a66e6d9833e1948beb79f31df075bb848a67388ccd3dea39ca34b7ad3a60',
}
BUILDS = {'933': HASHES, '994': HASHES994, '1132': HASHES1132}


def plan(role, hub, build='933'):
    if build not in BUILDS:
        raise ValueError('Unknown build')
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
    if build in ('994', '1132'):
        env.extend(['UNIQUE988=1', 'WIDE982=1'])
    if build == '1132':
        env.extend(['SPAN1034=1', 'FAST1083=1', 'FAST1087=1', 'FAST1093=1',
                    'FAST1097=1', 'FAST1101=1', 'FAST1112=1'])
    args = ['./cut' + build, 'weights/WARMIND-1214.gguf']
    if role == 'front':
        args += ['--backend', 'hip', '--layers', '11', '--stage-connect', hub + ':50851',
                 '--stage-token-file', 'stage.token', '--http', '127.0.0.1:18124',
                 '--http-sampling', 'greedy', '--context', '262144', '--max-positions',
                 '262144', '--default-max-tokens', '2048', '--model-id', 'Warmind-1214-Native-Strix-3']
    else:
        args += ['--role', 'pipeline-stage', '--stage-peer-chunk', '524288']
        if role == 'hub':
            args += ['--stage-peer-thread', '--stage-timeline', f'./timeline{build}.csv']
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
    p.add_argument('--build', choices=BUILDS, default='933')
    p.add_argument('--check-engine', action='store_true', help='Verify the local cut<build> binary against the original')
    a = p.parse_args()
    flags, env, args = plan(a.role, a.hub, a.build)
    expected = BUILDS[a.build][a.role]
    if a.check_engine:
        with Path('cut' + a.build).open('rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != expected:
                p.error('Engine differs from the measured binary for this role')
    print('# Original binary SHA-256', expected)
    print('# Additional marker files during benchmark', *flags)
    print('env ' + shlex.join(env + args))


if __name__ == '__main__':
    main()
