"""
Build: cd csrc && pip install -e .
   or: cd csrc && python setup.py install
"""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="navsim_cuda",
    ext_modules=[
        CUDAExtension(
            "navsim_cuda",
            ["navsim.cpp", "navsim_kernel.cu"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
