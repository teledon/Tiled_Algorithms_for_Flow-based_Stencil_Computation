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
#define __cswap(i, j) { \
    bool cond = u[j] < u[i]; \
    real_t temp_u = u[i]; \
    u[i] = cond ? u[j] : temp_u; \
    u[j] = cond ? temp_u : u[j]; \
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
                               const real_t* const __restrict__ Sz, const real_t* const __restrict__ Sh, real_t* const __restrict__ Sf)
{
    integer_t i = blockIdx.y * blockDim.y + threadIdx.y;
    integer_t j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < i_start || i >= i_end || j < j_start || j >= j_end )
        return;

    real_t u[NEIGBORHOOD_SIZE];  // NEIGBORHOOD_SIZE = 5
    real_t u_origin[NEIGBORHOOD_SIZE];
    
    real_t m = GET(Sh, c, i, j) - P_EPSILON;
    if ( m <= 0.0 ) return;

    #define avg_sum m

    // read neigbourhood data while sorting via insertion sorting network with 5 (NEIGBORHOOD_SIZE) wires
    u[0] = GET(Sz, c, i, j);
    u[1] = GET(Sz, c, i + Xi[1], j + Xj[1]);
    u[2] = GET(Sz, c, i + Xi[2], j + Xj[2]);
    u[3] = GET(Sz, c, i + Xi[3], j + Xj[3]);
    u[4] = GET(Sz, c, i + Xi[4], j + Xj[4]);

    u[0] += P_EPSILON;
    u[1] += GET(Sh, c, i + Xi[1], j + Xj[1]);
    u[2] += GET(Sh, c, i + Xi[2], j + Xj[2]);
    avg_sum += u[0] + u[1];
    u_origin[0] = u[0];
    u_origin[1] = u[1];
    __insnet_1;

    avg_sum += u[2];
    u_origin[2] = u[2];
    __insnet_2;

    u[3] += GET(Sh, c, i + Xi[3], j + Xj[3]);
    u[4] += GET(Sh, c, i + Xi[4], j + Xj[4]);
    avg_sum += u[3];
    u_origin[3] = u[3];
    __insnet_3;

    avg_sum += u[4];
    u_origin[4] = u[4];
    __insnet_4;

    // compute min diff on sorted neigborhood data
    int8_t avg_count = NEIGBORHOOD_SIZE;
    for ( int8_t n=NEIGBORHOOD_SIZE-1; n>=0; --n )
        if ( u[n] * avg_count >= avg_sum )  // u[n] >= avg
        {
            avg_sum -= u[n];
            avg_count -= 1;
        }
    
    real_t average = (avg_count > 0 ) ? (avg_sum / avg_count) : 0.0;

    #pragma unroll
    for ( uint8_t n=1; n<NEIGBORHOOD_SIZE; ++n )
    {
        real_t u_n = u_origin[n];
        real_t f_out = (u_n >= average) ? 0.0 : ((average - u_n) * P_R);
        BUF_SET(Sf, r, c, (n-1), i, j, f_out);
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
