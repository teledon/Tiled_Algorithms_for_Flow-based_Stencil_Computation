#include <iostream>
using namespace std;
#include <cuda.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <time.h>
#include "util.hpp"
#include "sciddicaT.hpp"
#include "bitwise.hpp"


// sorting network compare-and-swap routine
#define __cswap(i, j) {  \
            real_t u_i = u[i]; \
            real_t u_j = u[j]; \
            u[i] = (u_i < u_j) ? u_i : u_j; \
            u[j] = (u_i < u_j) ? u_j : u_i; \
            uint8_t idx_i = idx_map[i]; \
            uint8_t idx_j = idx_map[j]; \
            idx_map[i] = (u_i < u_j) ? idx_i : idx_j; \
            idx_map[j] = (u_i < u_j) ? idx_j : idx_i; \
        }

// insertion sorting network with 5 (NEIGBORHOOD_SIZE) wires
// where __insnet_i denotes the i-th step of the network
#define __insnet_0 ;
#define __insnet_1 {                                              __cswap(0, 1); }
#define __insnet_2 {                               __cswap(1, 2); __cswap(0, 1); }
#define __insnet_3 {                __cswap(2, 3); __cswap(1, 2); __cswap(0, 1); }
#define __insnet_4 { __cswap(3, 4); __cswap(2, 3); __cswap(1, 2); __cswap(0, 1); }


__global__
void sciddicaTFlowsComputation(const integer_t i_start, const integer_t i_end, const integer_t j_start, const integer_t j_end, const integer_t r, const integer_t c,
                               const real_t* const __restrict__ Sz, real_t* const __restrict__ Sh, real_t* const __restrict__ Sf)
{
    integer_t i = blockIdx.y * blockDim.y + threadIdx.y;
    integer_t j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < i_start || i >= i_end || j < j_start || j >= j_end )
        return;

    real_t u[NEIGBORHOOD_SIZE];  // NEIGBORHOOD_SIZE = 5
    uint8_t idx_map[NEIGBORHOOD_SIZE] = {0, 1, 2, 3, 4};
    
    real_t m = GET(Sh, c, i, j) - P_EPSILON;
    if ( m <= 0.0 ) return;

    #define avg_sum m

    // read neigbourhood data while sorting via insertion sorting network with 5 (NEIGBORHOOD_SIZE) wires
    u[0] = GET(Sz, c, i, j) + P_EPSILON;
    u[1] = GET(Sz, c, i + Xi[1], j + Xj[1]) +
           GET(Sh, c, i + Xi[1], j + Xj[1]);
    avg_sum += u[0];
    __insnet_0;

    u[2] = GET(Sz, c, i + Xi[2], j + Xj[2]) +
           GET(Sh, c, i + Xi[2], j + Xj[2]);
    avg_sum += u[1];
    __insnet_1;

    u[3] = GET(Sz, c, i + Xi[3], j + Xj[3]) +
           GET(Sh, c, i + Xi[3], j + Xj[3]);
    avg_sum += u[2];
    __insnet_2;
    
    u[4] = GET(Sz, c, i + Xi[4], j + Xj[4]) +
           GET(Sh, c, i + Xi[4], j + Xj[4]);
    avg_sum += u[3];
    __insnet_3;

    avg_sum += u[4];
    __insnet_4;

    // compute min diff on sorted neigborhood data
    int8_t avg_count = NEIGBORHOOD_SIZE;
    for ( int8_t n=NEIGBORHOOD_SIZE-1; n>=0; --n )
        if ( u[n] * avg_count >= avg_sum )  // u[n] >= avg
        {
            avg_sum -= u[n];
            avg_count -= 1;
        }
    
    real_t average = avg_sum / avg_count;
    
    #pragma unroll
    for ( uint8_t n=0; n<NEIGBORHOOD_SIZE; ++n )
    {
        real_t f_out = (n >= avg_count) ? 0.0 : ((average - u[n]) * P_R);
        uint8_t i_n = idx_map[n];
        uint8_t store_idx = (i_n == 0) ? 0 : (i_n - 1);  // safe index calculation preventing any underflow hazard so the compiler...

        // ...converts this if-stamement into a hardware-predicated store instruction
        if ( i_n != 0 )
            BUF_SET(Sf, r, c, store_idx, i, j, f_out);
    }
}

__global__
void sciddicaTWidthUpdate(const integer_t i_start, const integer_t i_end, const integer_t j_start, const integer_t j_end, const integer_t r, const integer_t c,
                          real_t* const __restrict__ Sh, const real_t* const __restrict__ Sf)
{
    integer_t i = blockIdx.y * blockDim.y + threadIdx.y;
    integer_t j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < i_start or i >= i_end or j < j_start or j >= j_end)
        return;

    real_t h_next;
    h_next = GET(Sh, c, i, j);
    h_next += BUF_GET(Sf, r, c, 3, i+Xi[1], j+Xj[1]) - BUF_GET(Sf, r, c, 0, i, j);
    h_next += BUF_GET(Sf, r, c, 2, i+Xi[2], j+Xj[2]) - BUF_GET(Sf, r, c, 1, i, j);
    h_next += BUF_GET(Sf, r, c, 1, i+Xi[3], j+Xj[3]) - BUF_GET(Sf, r, c, 2, i, j);
    h_next += BUF_GET(Sf, r, c, 0, i+Xi[4], j+Xj[4]) - BUF_GET(Sf, r, c, 3, i, j);

    SET(Sh, c, i, j, h_next);
}


class SciddicaTCudaNaiveMindiff: public SciddicaTCuda<SciddicaTCudaNaiveMindiff>
{
    friend class SciddicaTCuda<SciddicaTCudaNaiveMindiff>;

public:
    SciddicaTCudaNaiveMindiff(char **argv): SciddicaTCuda(argv) {}

protected:
    void init_extras()
    {
        Sf = addLayer2D(ADJACENT_CELLS* r, c); // Allocates the Sf substates grid, 
                                               //   having one layer for each adjacent cell
        memPrefetch(Sf, sizeof(real_t)*r*c*ADJACENT_CELLS);
    }
    
    void free_extras()
        { cudaFree(Sf); }

    inline void launch_flows_computation_kernel()
        { sciddicaTFlowsComputation<<<grid_size,block_size>>>(i_start, i_end, j_start, j_end, r, c, Sz, Sh, Sf); }
    inline void launch_width_update_kernel()
        { sciddicaTWidthUpdate<<<grid_size,block_size>>>(i_start, i_end, j_start, j_end, r, c, Sh, Sf); }

private:
    real_t *Sf;  // Sf: 4 substates containing the flows towards the 4 neighs
};


int main(int argc, char **argv)
{
    SciddicaTCudaNaiveMindiff sciddicaT(argv);
    return sciddicaT.execute();
}
