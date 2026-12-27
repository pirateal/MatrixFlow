// MatrixFlow experiment: reversible nonlinear 4D FP4 lattice mixing.
// Each coordinate is a nibble (Z16). The triangular cross-axis map is bijective:
// decode in reverse coordinate order to recover every original nibble exactly.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
#include <algorithm>

struct Cell4 { uint8_t x0,x1,x2,x3; };
static inline uint8_t n4(unsigned x) { return uint8_t(x & 15u); }
static inline Cell4 forward(Cell4 x) {
    const uint8_t y0=n4(x.x0);
    const uint8_t y1=n4(x.x1 + (x.x0*x.x0 + 3*x.x0 + 1));
    const uint8_t y2=n4(x.x2 + (x.x0*x.x1 + 5*x.x1 + x.x0));
    const uint8_t y3=n4(x.x3 + (x.x0*x.x2 + x.x1*x.x1 + 7*x.x2 + x.x1));
    return {y0,y1,y2,y3};
}
static inline Cell4 inverse(Cell4 y) {
    const uint8_t x0=y.x0;
    const uint8_t x1=n4(y.x1 - (x0*x0 + 3*x0 + 1));
    const uint8_t x2=n4(y.x2 - (x0*x1 + 5*x1 + x0));
    const uint8_t x3=n4(y.x3 - (x0*x2 + x1*x1 + 7*x2 + x1));
    return {x0,x1,x2,x3};
}
static volatile uint64_t sink=0;
int main() {
    // Exhaustively validate all 16^4 possible 4D FP4 cells.
    uint64_t checksum=0;
    const auto t0=std::chrono::steady_clock::now();
    for(unsigned a=0;a<16;++a) for(unsigned b=0;b<16;++b)
      for(unsigned c=0;c<16;++c) for(unsigned d=0;d<16;++d) {
        Cell4 x{uint8_t(a),uint8_t(b),uint8_t(c),uint8_t(d)};
        Cell4 y=forward(x), z=inverse(y);
        if(x.x0!=z.x0||x.x1!=z.x1||x.x2!=z.x2||x.x3!=z.x3) {
          std::cerr<<"round_trip=FAIL input="<<a<<","<<b<<","<<c<<","<<d<<"\n";return 2;
        }
        checksum += unsigned(y.x0)+3u*unsigned(y.x1)+5u*unsigned(y.x2)+7u*unsigned(y.x3);
    }
    const auto t1=std::chrono::steady_clock::now();
    sink=checksum;
    const double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cout<<"lattice=4d_triangular_nonlinear_fp4 domain=16^4 cells=65536\n";
    std::cout<<"arithmetic=Z16 cross_axis_terms=nonlinear bijective=yes\n";
    std::cout<<"round_trip=PASS checksum="<<checksum<<" exhaustive_cells=65536\n";
    std::cout<<"validation_ms="<<ms<<"\n";
    std::cout<<"note=This validates exact reversible structure, not a speedup claim.\n";
    return 0;
}
