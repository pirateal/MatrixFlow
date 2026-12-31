// Differential harness: programme-owned flat kernel vs pinned Pass14 source.
// The historical source is checked out by CI at 8ec363daa8ed5553c4697586bae9be1462fd3ed2.
#define main matrixflow_historical_pass14_main
#include "historical-source/experiments/computational_architecture/fp4_weighted_4d_mesh.cpp"
#undef main

#define main matrixflow_portable_demo_main
#include "weighted_4d_portable.cpp"
#undef main

static bool qualify_side(int side) {
    constexpr int iterations = 2;
    const std::array<int,4> dims{2*side, 2*side, 4*side, 4*side};
    const std::size_t count = static_cast<std::size_t>(dims[0])*dims[1]*dims[2]*dims[3];
    std::uint32_t seed = 0x4d463432u;
    std::vector<std::uint8_t> state(count), input(count);
    for (std::size_t i=0; i<count; ++i) {
        seed=seed*1664525u+1013904223u; state[i]=static_cast<std::uint8_t>((seed>>24u)&15u);
        seed=seed*1664525u+1013904223u; input[i]=static_cast<std::uint8_t>((seed>>24u)&15u);
    }

    const auto field = matrixflow::make_field_table();
    auto portable = state;
    for (int i=0; i<iterations; ++i) portable=matrixflow::step(portable,input,side,field);

    const int tile_count=side*side*side*side;
    std::vector<Grid> historical_state(static_cast<std::size_t>(tile_count));
    std::vector<Grid> historical_input(static_cast<std::size_t>(tile_count));
    for (int a=0; a<dims[0]; ++a) for (int b=0; b<dims[1]; ++b)
    for (int c=0; c<dims[2]; ++c) for (int d=0; d<dims[3]; ++d) {
        const auto flat=matrixflow::index4(a,b,c,d,dims);
        const int tile=tile_index(a/2,b/2,c/4,d/4,side);
        const int local=(a%2)*32+(b%2)*16+(c%4)*4+(d%4);
        historical_state[static_cast<std::size_t>(tile)][static_cast<std::size_t>(local)]=state[flat];
        historical_input[static_cast<std::size_t>(tile)][static_cast<std::size_t>(local)]=input[flat];
    }

    init_mul();
    Masks masks;
    const auto scalar=run_scalar(historical_state,historical_input,side,iterations);
    std::vector<P4> packed_state(static_cast<std::size_t>(tile_count));
    std::vector<P4> packed_input(static_cast<std::size_t>(tile_count));
    for (int tile=0; tile<tile_count; ++tile) {
        packed_state[static_cast<std::size_t>(tile)]=enc(historical_state[static_cast<std::size_t>(tile)]);
        packed_input[static_cast<std::size_t>(tile)]=enc(historical_input[static_cast<std::size_t>(tile)]);
    }
    const auto bitsliced=run_bits(packed_state,packed_input,side,iterations,masks);
    const auto anf=run_bits_optimized_anf(packed_state,packed_input,side,iterations,masks);

    bool scalar_equal=true, bitsliced_equal=true, anf_equal=true;
    for (int a=0; a<dims[0]; ++a) for (int b=0; b<dims[1]; ++b)
    for (int c=0; c<dims[2]; ++c) for (int d=0; d<dims[3]; ++d) {
        const auto flat=matrixflow::index4(a,b,c,d,dims);
        const int tile=tile_index(a/2,b/2,c/4,d/4,side);
        const int local=(a%2)*32+(b%2)*16+(c%4)*4+(d%4);
        const auto expected=portable[flat];
        scalar_equal &= scalar[static_cast<std::size_t>(tile)][static_cast<std::size_t>(local)]==expected;
        bitsliced_equal &= dec(bitsliced[static_cast<std::size_t>(tile)])[static_cast<std::size_t>(local)]==expected;
        anf_equal &= dec(anf[static_cast<std::size_t>(tile)])[static_cast<std::size_t>(local)]==expected;
    }
    std::cout << "weighted_4d_differential side=" << side << " nodes=" << count
              << " iterations=" << iterations
              << " historical_scalar=" << (scalar_equal ? "PASS" : "FAIL")
              << " historical_bitsliced=" << (bitsliced_equal ? "PASS" : "FAIL")
              << " historical_shared_anf=" << (anf_equal ? "PASS" : "FAIL") << "\n";
    return scalar_equal && bitsliced_equal && anf_equal;
}

int main() {
    const bool side2=qualify_side(2);
    const bool side3=qualify_side(3);
    return side2 && side3 ? 0 : 1;
}
