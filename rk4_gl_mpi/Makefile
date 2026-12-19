CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++17 -fopenmp-simd -Wall -Wextra
MPICXXFLAGS = -O3 -march=native -fopenmp-simd -std=c++17 -Wall -Wextra -DOMPI_SKIP_MPICXX=1

all: rk4_gl_seq rk4_gl_mpi

rk4_gl_seq: src/rk4_gl_seq.cpp
	mkdir -p results
	$(CXX) $(CXXFLAGS) src/rk4_gl_seq.cpp -o rk4_gl_seq

rk4_gl_mpi: src/rk4_gl_mpi.cpp
	mkdir -p results
	$(MPICXX) $(MPICXXFLAGS) src/rk4_gl_mpi.cpp -o rk4_gl_mpi

clean:
	rm -f rk4_gl_seq rk4_gl_mpi