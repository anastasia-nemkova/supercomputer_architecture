CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -march=native -ffp-contract=off -std=c++17 -Wall -Wextra
MPICXXFLAGS = $(CXXFLAGS) -DOMPI_SKIP_MPICXX=1

all: quickhull_seq quickhull_mpi

quickhull_seq: src/quickhull_seq.cpp src/quickhull_core.hpp
	mkdir -p results
	$(CXX) $(CXXFLAGS) $< -o $@

quickhull_mpi: src/quickhull_mpi.cpp src/quickhull_core.hpp
	mkdir -p results
	$(MPICXX) $(MPICXXFLAGS) $< -o $@

clean:
	rm -f quickhull_seq quickhull_mpi
	rm -rf results

.PHONY: all clean
