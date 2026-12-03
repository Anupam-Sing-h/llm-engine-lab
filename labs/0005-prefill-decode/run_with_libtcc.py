"""Compile and run the pinned Stories15M C examples on x64 Windows with libtcc 0.9.27."""

import argparse
import ctypes as ct
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description='Compile and run C with the TinyCC library.')
parser.add_argument('--tcc-dir', type=Path, required=True)
parser.add_argument('--include', type=Path, action='append', default=[])
parser.add_argument('--source', type=Path, action='append', required=True)
parser.add_argument('arguments', nargs=argparse.REMAINDER)
args = parser.parse_args()

root = args.tcc_dir.resolve()
lib = ct.CDLL(str(root / 'libtcc.dll'))

def api(name, result, *parameters):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = parameters
    return fn

state = ct.c_void_p
TCC_OUTPUT_MEMORY = 1
new = api('tcc_new', state)
delete = api('tcc_delete', None, state)
set_lib_path = api('tcc_set_lib_path', None, state, ct.c_char_p)
set_output = api('tcc_set_output_type', ct.c_int, state, ct.c_int)
add_include = api('tcc_add_include_path', ct.c_int, state, ct.c_char_p)
add_system_include = api('tcc_add_sysinclude_path', ct.c_int, state, ct.c_char_p)
add_file = api('tcc_add_file', ct.c_int, state, ct.c_char_p)
add_symbol = api('tcc_add_symbol', ct.c_int, state, ct.c_char_p, ct.c_void_p)
run = api('tcc_run', ct.c_int, state, ct.c_int, ct.POINTER(ct.c_char_p))

context = new()
if not context:
    sys.exit('tcc_new failed')
try:
    set_lib_path(context, os.fsencode(root))
    if set_output(context, TCC_OUTPUT_MEMORY) != 0:
        sys.exit('Could not select TCC_OUTPUT_MEMORY')
    if add_system_include(context, os.fsencode(root / 'include' / 'winapi')) != 0:
        sys.exit('Could not add the TinyCC WinAPI headers')
    crt = ct.CDLL('msvcrt')
    for name in ('sqrtf', 'expf', 'powf', 'cosf', 'sinf'):
        if add_symbol(context, name.encode('ascii'), ct.cast(getattr(crt, name), ct.c_void_p)) != 0:
            sys.exit(f'Could not link {name}')
    crt.ftell.argtypes = [ct.c_void_p]
    crt.ftell.restype = ct.c_long
    # Match the FILE* CRT. The pinned checkpoint fits in the 32-bit ftell range.
    ftelli64 = ct.CFUNCTYPE(ct.c_longlong, ct.c_void_p)(crt.ftell)
    if add_symbol(context, b'_ftelli64', ct.cast(ftelli64, ct.c_void_p)) != 0:
        sys.exit('Could not link the Stories15M ftell adapter')
    for directory in args.include:
        if add_include(context, os.fsencode(directory.resolve())) != 0:
            sys.exit(f'Could not add include path {directory}')
    for source in args.source:
        if add_file(context, os.fsencode(source.resolve())) != 0:
            sys.exit(f'Could not compile {source}')
    argv = [args.source[0].name] + (args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments)
    c_argv = (ct.c_char_p * (len(argv) + 1))(*(os.fsencode(arg) for arg in argv), None)
    sys.exit(run(context, len(argv), c_argv))
finally:
    delete(context)
