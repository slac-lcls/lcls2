project(
  'lcls',
  'cpp',
  'cython',
  version: '4.3.0',
  default_options: [
    'cpp_std=c++20',
    'libdir=lib',
    'b_lto=true',
    'b_ndebug=true',
  ]
)

conda_base = get_option('conda_prefix')
cuda_base = get_option('custom_cuda_path')
cc = meson.get_compiler('cpp')
ar = find_program('gcc-ar', required: true)
py = import('python').find_installation(pure: false)
python_dep = py.dependency(embed: true)

numpy_dep = dependency('numpy')

# Have to set the linker flags manually, as nvcc's linker conflicts with
# the gcc linker args that conda sets.
# Only applies when a Conda environment is actually in use (conda_prefix set).
# In a manylinux container build, conda_base is empty and these flags are
# skipped entirely so we fall back to the compiler's default system paths.
if conda_base != ''
add_project_link_arguments(
  [
    '-Wl,-O2',
    '-Wl,--sort-common',
    '-Wl,--as-needed',
    '-Wl,--gc-sections',
    '-Wl,-z,relro',
    '-Wl,-z,now',
    '-Wl,--disable-new-dtags',
    '-Wl,--allow-shlib-undefined',
    '-Wl,-rpath,' + join_paths(conda_base, 'lib'),
    '-Wl,-rpath-link,' + join_paths(conda_base, 'lib'),
    '-L' + join_paths(conda_base, 'lib'),
    '-L' + join_paths(conda_base, 'targets/x86_64-linux/lib'),
    '-L' + join_paths(conda_base, 'targets/x86_64-linux/lib/stubs'),
  ],
  language: 'cpp'
)

add_project_link_arguments(
  [
    '-Xlinker=-O2',
    '-Xlinker=--as-needed',
    '-Xlinker=--gc-sections',
    '-Xlinker=-z,relro',
    '-Xlinker=-z,now',
    '-Xlinker=-rpath,' + join_paths(conda_base, 'lib'),
    '-L' + join_paths(conda_base, 'lib'),
    '-L' + join_paths(conda_base, 'targets/x86_64-linux/lib'),
  ],
  language: 'cuda'
)
endif

# EPICS is only relevant to DAQ libraries. Without this guard, every shared
# library in the project (including xtcdata/psalg/psana, which never touch
# EPICS) gets an EPICS path baked into its RPATH even when build_daq=false.
epics_lib = join_paths(get_option('epics_base'), 'lib', get_option('epics_host_arch'))
if get_option('build_daq')
  libdir_install_rpath = join_paths(get_option('prefix'), get_option('libdir')) + ':' + epics_lib
else
  libdir_install_rpath = join_paths(get_option('prefix'), get_option('libdir'))
endif
bindir_install_rpath = join_paths(get_option('prefix'), get_option('bindir'))

# The vendored aes-stream-drivers headers in psdaq/psdaq/aes-stream-drivers include
# their siblings with angle brackets -- DataDriver.h does #include <AxisDriver.h> --
# so that directory has to be on the search path.  Doing it here rather than editing
# the headers keeps them byte-identical to upstream, so syncing them stays a plain
# copy with nothing to re-apply afterwards.
#
# -isystem rather than -I because they are third-party: their warnings are not ours
# to fix.  Has to precede the subdir() calls below, since add_project_arguments()
# cannot follow a target declaration.
add_project_arguments(
  '-isystem', meson.current_source_dir() / 'psdaq/psdaq/aes-stream-drivers',
  language: ['cpp', 'cuda'],
)

subdir('xtcdata')
subdir('psalg')
subdir('psana')

if add_languages('cuda', native: false, required: false)
  cuda_dep = dependency(
    'cuda',
    modules: ['cudart', 'cuda', 'cufile'],
    static: false,
    required: false
  )
else
  cuda_dep = dependency('', required: false)
endif

if cuda_dep.found()
  cmake = import('cmake')
  cmk_opts = cmake.subproject_options()
  cmk_opts.add_cmake_defines({'CMAKE_BUILD_TYPE': 'RelWithDebInfo'})
  cmk_opts.add_cmake_defines({'CMAKE_CUDA_ARCHITECTURES': '86;90;120'})
  cmk_opts.set_override_option('cpp_std', 'c++17')
  cmk_opts.set_override_option('cuda_std', 'c++17')
  # Build fails with the following (which the old method had)?
  #cmk_opts.append_compile_args('cuda', '-rdc=true')
  cmk_opts.set_override_option('warning_level', '0')
  cmk_opts.append_compile_args('cpp', '-w')
  cmk_opts.append_compile_args('cuda', '-Xcompiler=-w')

  # 6/16/26: Comment these out as they produce lots of warnings
  #cusz_proj = cmake.subproject('cusz', options: cmk_opts)
  #cuszp_proj = cmake.subproject('cuszp', options: cmk_opts)

  # DRP-algos needed for both the DAQ and psana/offline builds
  DrpAlgos_dep = dependency('DrpAlgos', fallback: ['DRP-algos', 'DrpAlgos_dep'])
endif

if get_option('build_daq')
  subdir('psdaq')
endif
