CC=g++
PYBIND_INCLUDES=$(shell echo `python -m pybind11 --includes`)
PYTHON_SUFFIX=$(shell echo `python3-config --extension-suffix`)
CPP_FLAGS=-O3 -Wall -std=c++17 -fopenmp -fipa-sra
PYBIND_FLAGS =-shared -fPIC
 
all: ans$(PYTHON_SUFFIX) _CXX$(PYTHON_SUFFIX)
 
ans$(PYTHON_SUFFIX): cpp_exts/rans/rans_interface.cpp
	$(CC) $(CPP_FLAGS) $(PYBIND_FLAGS) $(PYBIND_INCLUDES) $^ -I ryg_rans/ -o $@

_CXX$(PYTHON_SUFFIX): cpp_exts/ops/ops.cpp
	$(CC) $(CPP_FLAGS) $(PYBIND_FLAGS) $(PYBIND_INCLUDES) $^ -o $@
