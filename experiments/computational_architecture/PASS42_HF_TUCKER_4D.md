# Pass42 — Imported-Weight 4D Tucker Cross-Lattice

A real matrix W[O,I] is reshaped into T[output_cell,input_cell,output_local,input_local]. The candidate has two shared outer bases and a local interaction core:

    T[o,i,c,d] ~= sum_(r,s) A[o,r] * G[r,s,c,d] * B[i,s]

This two-sided Tucker/HOSVD representation is approximate for arbitrary dense model weights. The implementation extracts A and B from the two outer-axis unfoldings, projects the local core G, stores FP16 factors, and optionally applies a sparse signed-INT4 residual.

For input X[b,i,d], inference contracts:

    Z[b,s,d] = sum_i B[i,s] * X[b,i,d]
    U[b,r,c] = sum_(s,d) G[r,s,c,d] * Z[b,s,d]
    Y[b,o,c] = sum_r A[o,r] * U[b,r,c]

The residual charges four coordinate indices, four bits per value, and its scale to storage. Factor creation and residual extraction are reported separately from steady-state application.

The initial imported-weight sweep tests SmolLM2-135M layer-15 gate/up/down matrices; rank pairs (16,16), (32,16), (32,32), (64,32); and residual densities 0%, 1%, 5%. All 36 unique cases must complete. Each projection must meet <=1% output relative error, >=1.0x coordinate-inclusive storage ratio, and >=1.0x measured apply speedup. Otherwise the acceptance report selects dense fallback. No candidate is deployed automatically.

Run the test with:

    python experiments/computational_architecture/test_hf_tucker_4d.py
