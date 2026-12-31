# MatrixFlow Architecture Research Dossier

**Status:** research baseline / living source of truth  
**Programme branch:** `matrixflow-multi-architecture-kernel-v1`  
**Scope:** reverse-engineer the mathematical foundations needed to turn the project's named computational architectures into independently executable kernels.  
**Important:** this dossier distinguishes published mathematics, MatrixFlow implementation evidence, and hypotheses that still require an explicit design decision. A related paper is not proof that MatrixFlow already implements that paper's model.

## 1. Research method and evidence levels

Work backwards from the executable behaviour and claims:

1. Inventory every extant source tree, test, workflow, benchmark, note and architecture document before designing new primitives.
2. Extract observable state encodings, operations, invariants, conversion paths, boundary conditions and reconstruction claims.
3. Identify the mathematical structure that those operations actually require (ring, field, group, tensor, graph, dynamical system, transform, channel, etc.).
4. Compare it with primary papers, surveys and standard mathematical references.
5. Write a minimal formal contract and an independent reference oracle.
6. Exhaustively verify small state spaces; use seeded property tests and independent implementations for larger spaces.
7. Only then promote a candidate to a native kernel. Preserve unresolved design questions rather than silently filling them with conventional assumptions.

Evidence labels used below:

- **PUBLISHED:** supported by an identified scholarly paper or mathematical reference.
- **REPOSITORY:** directly implemented or tested in MatrixFlow source/CI. Cite exact branch, file, commit and run when recorded.
- **DERIVED:** follows mathematically from stated definitions; include a proof or exhaustive check.
- **HYPOTHESIS:** plausible interpretation requiring confirmation or a discriminating experiment.
- **UNKNOWN:** insufficient information; do not claim implementation or validation.

## 2. Critical mathematical distinctions

### 2.1 Four-bit symbols are not one universal algebra

A 4-bit storage word has 16 possible bit patterns. The bit pattern alone does not define arithmetic.

- **Z/16Z:** integer residues modulo 16. Addition and multiplication wrap modulo 16. This is a commutative ring, not a field; for example, 2 is nonzero but (2\times8=0\pmod{16}), so 2 has no multiplicative inverse.
- **GF(2)^4:** four independent Boolean coordinates, with componentwise XOR as vector addition. This is a 4-dimensional vector space over GF(2); it is not automatically a field multiplication.
- **GF(16):** a field with 16 elements, constructed for example as GF(2)[x]/(p(x)) for a specified irreducible degree-4 polynomial. Its multiplication depends on the chosen polynomial/basis.
- **IEEE-style FP4:** a floating-point encoding requires an explicit sign/exponent/mantissa layout, special-value policy and rounding rules. It is not interchangeable with any of the above.

**Kernel rule:** every API, file format and experiment must name its algebra and encoding. Never label Z16 arithmetic as GF(16), or bitwise XOR as FP4 addition. Record basis and polynomial when GF(16) is used.

Mathematical reference: Wolfram MathWorld, “Finite Field” (finite fields have prime-power order; GF(16) is a field, while Z/16Z has zero divisors): https://mathworld.wolfram.com/FiniteField.html. Further exposition: https://maths-people.anu.edu.au/brent/pd/osbornet4.pdf.

### 2.2 Topology is independent of state algebra

A line, rectangular grid, torus, cylinder, graph and six-axis lattice may all store the same state symbols but have different neighbour relations and boundary conditions. The topology must be specified separately from the state algebra.

For every topology record:
- coordinate domain and axis order;
- finite/infinite extent and shape;
- periodic, open, reflective or fixed-value boundaries per axis;
- neighbour set and direction ordering;
- whether adjacency is static or changes during execution;
- whether updates are synchronous, phased, event-driven or asynchronous;
- conservation, reversibility and locality requirements.

### 2.3 Reversibility is a property to prove

A forward transform is not reversible merely because a reverse-looking routine exists. Specify a map (F:S\to S), an inverse (G), and prove/test (G(F(x))=x) over the declared domain. If information is moved into auxiliary state, that state is part of the output and must be preserved. For finite state spaces, exhaustive injectivity/inverse checks are practical for small kernels.

Kari's survey covers cellular-automaton reversibility, conservation laws, universality and topological dynamics. Morita's survey covers reversible circuits, Turing machines and reversible cellular automata. Reversible systems can be computationally universal, but reversibility must be established from the actual local/global rules.

## 3. Architecture research tracks

### 3.1 FP4 logic fabric and four-bit algebra

**Repository evidence:** MatrixFlow already has truth-table descriptors for all 16 two-input Boolean functions, composed logic examples and a C-based FP4 fabric. Existing experiments distinguish Z16, GF(2)^4 and GF(16) operations. The programme's earlier runner campaigns validated existing code, but each algebra remains its own contract.

**Research direction:**
- Treat a logic descriptor as a finite truth table with explicit input arity, output width and symbol encoding.
- Exhaustively verify all input combinations for each primitive.
- Verify composition by comparing composed descriptors against direct truth-table evaluation.
- Keep arithmetic kernels separate from Boolean logic and finite-field kernels.
- Specify bit ordering, nibble packing, endianness and overflow.

**K1/K2 acceptance:** exhaustive primitive oracle, multi-gate composition, serialized netlist round-trip, x86-64/ARM64 equivalence.

### 3.2 Babylonian S60 / sexagesimal computation

**PUBLISHED:** Babylonian mathematics used a base-60 place-value system for integers and fractions; reciprocal and multiplication tables were important computational aids. Asger Aaboe's scholarly chapter provides historical context.

**Repository evidence:** the S60 workstream has native six-plane arithmetic, exact arithmetic tests and an S60-to-FP4 bridge. Previous validation recorded 35/35 arithmetic combinations per architecture, 5,000 randomized cases and cross-ISA tests. Those results establish the tested implementation, not a claim that historical Babylonian procedures were identical to the software kernel.

**Research direction:**
- Define whether digits are 0..59, binary six-bit planes, or a redundant/normalized representation.
- Define sign, radix point, carry/borrow, normalization and precision.
- Separate exact integer sexagesimal arithmetic from fractional place-value arithmetic.
- Document the six-plane encoding as a representation, not as proof that the arithmetic itself is a six-valued field.
- Define conversion to FP4 with explicit range, rounding and loss behaviour.

Primary historical reference: Asger Aaboe, “Babylonian mathematics, astrology, and astronomy,” *The Cambridge Ancient History* (Cambridge University Press): https://www.cambridge.org/core/books/abs/cambridge-ancient-history/babylonian-mathematics-astrology-and-astronomy/57E3BD48E8A7C2B70E7F574733109462.

### 3.3 Cellular / lattice / toroidal / Matrix Cylinder computation

**PUBLISHED:** cellular automata are discrete dynamical systems of local state elements with local update rules. Jarkko Kari's survey reviews reversibility, conservation, universality and topology. Reversible cellular automata literature distinguishes local rule reversibility from global reversibility.

**Repository evidence:** the 8x8 toroidal FP4 kernel has explicit periodic topology and a GF(16)-based nonlinear update; the Matrix Cylinder candidate uses open rows and periodic columns with a Z16 stencil. These are distinct kernels and must not be collapsed.

**Research direction:**
- Write the global state as a function over a finite coordinate domain.
- Define neighbourhood and local transition function independently.
- For a torus, periodicity applies on both axes; for a cylinder, only the circumference wraps and the axial direction has endpoints.
- Compare scalar reference and optimized/bit-sliced implementations state-for-state.
- Test edge/corner cells, minimal dimensions, odd dimensions, wrap seams and invalid coordinates.
- For reversibility, test the global map, not just each cell's local lookup table.

**Matrix Cylinder caution:** the current bounded-row/periodic-column stencil is a provisional K1 candidate, not yet the recovered canonical Matrix Cylinder. Search for original design notes and historical code before promotion.

References:
- Jarkko Kari, “Theory of cellular automata: A survey,” *Theoretical Computer Science* 334 (2005), 3–33. DOI: https://doi.org/10.1016/j.tcs.2004.11.021
- Jarkko Kari, “Reversibility of 2D cellular automata is undecidable,” *Physica D* 45 (1990), 379–385. DOI: https://doi.org/10.1016/0167-2789(90)90195-U
- “Reversible computing and cellular automata—A survey,” *Theoretical Computer Science* 395 (2008), 101–131. DOI: https://doi.org/10.1016/j.tcs.2008.01.041

### 3.4 Six-axis tensors and hyperlattices

**PUBLISHED:** tensor decompositions such as CANDECOMP/PARAFAC (CP) express a multidimensional tensor as a sum of rank-one outer products. This is a mathematical factorization, not automatically a new processor architecture.

**Repository evidence:** MatrixFlow contains six-axis tensor projection/contraction and feedback experiments. Existing tests required fixture corrections to align tensor rank/axis shape and input dimensions; corrected x86-64/ARM64 campaigns passed.

**Research direction:**
- Define axis order, extents, index convention, storage order and scalar domain.
- Distinguish dense tensor semantics from CP factor storage and from the six-axis connectivity/topology.
- Specify contraction indices and output shape explicitly.
- Test against a simple dense reference for small shapes.
- Include degenerate dimensions, rank-one cases and non-contiguous layouts.
- Define whether the six axes are semantic dimensions, physical routing dimensions or both.

### 3.5 Holographic associative memory

**PUBLISHED:** Tony Plate's Holographic Reduced Representations (HRRs) use circular convolution to bind distributed vectors and support compositional representations. The memory trace can be noisy; a separate associative cleanup memory may be needed. This is a strong mathematical precedent for associative vector memory, but it is not synonymous with optical holography or exact lossless storage.

**Repository evidence:** MatrixFlow has a holographic associative-memory workstream with address generation, recall and a separate exact-payload recovery tier. Preserve the distinction between approximate associative retrieval and exact identity/payload verification.

**Research direction:**
- Define vector domain, dimension, binding operation, bundling operation and inverse/unbinding.
- Measure cross-talk and retrieval error as memory load grows.
- Separate similarity score from exact tag match.
- Store exact payload in a lossless tier when exact recovery is required.
- Verify deterministic recall and collision handling.

Reference: Tony A. Plate, “Holographic Reduced Representations,” *IEEE Transactions on Neural Networks* 6(3), 1995, 623–641. Available copy: https://pages.ucsd.edu/~msereno/170/readings/06-Holographic.pdf. Follow-up mathematical analysis: Kelly, Blostein & Mewhort (2013), DOI https://doi.org/10.1037/a0030301.

### 3.6 Computational wave optics / diffractive computation

**PUBLISHED:** Lin et al. introduced diffractive deep neural networks with passive diffractive layers designed collectively; their work demonstrated terahertz implementations for classification and lensing. The mathematical software model uses complex wave fields, propagation operators and phase/amplitude modulation.

**Repository evidence:** MatrixFlow has sampled computational wave-optics and multi-plane diffractive-network experiments. A CPU simulation is not a physical optical computer.

**Research direction:**
- Define complex field representation and normalization.
- Define propagation model (e.g. Fresnel or angular-spectrum) and sampling assumptions.
- Define phase-mask operator and plane spacing.
- Verify propagation against an independent numerical reference and conservation/energy behaviour under the selected model.
- Test resolution, aliasing, boundary padding and numerical precision.
- Keep physical hardware claims separate from simulated field propagation.

Reference: Xing Lin et al., “All-optical machine learning using diffractive deep neural networks,” *Science* 361 (2018), 1004–1008. DOI: https://doi.org/10.1126/science.aat8084. Preprint: https://arxiv.org/abs/1804.08711.

### 3.7 Reversible lattice storage and integer wavelets

**PUBLISHED:** reversible computation and reversible cellular automata provide established frameworks for information-preserving transformations. Integer-to-integer wavelet transforms (including lifting-based constructions) can be exactly invertible when rounding conventions and update order are specified.

**Repository evidence:** MatrixFlow's reversible storage experiments include FP4-symbol lattice transforms, nibble packing and integer 5/3 wavelets.

**Research direction:**
- Specify every lifting step and exact integer rounding rule.
- Test encode/decode equality for all small inputs and randomized larger payloads.
- Verify packed representation byte-for-byte, including odd lengths and padding.
- Separate reversible transform from compression; exact invertibility does not imply size reduction.
- Account for auxiliary state and metadata.

Reference for reversible computation: Kari et al. survey above; use the exact implementation's transform specification as the primary source for arithmetic details.

### 3.8 Virtual volume-holographic channel / multiplexed storage

**Repository evidence:** MatrixFlow has a virtual channel/storage track with page multiplexing, address selection, ECC and spatial-channel experiments.

**Research direction:**
- Formalize as a communication/storage channel with encoder, channel model, decoder and integrity check.
- Define page addressing and interference/crosstalk model.
- Specify ECC code, code rate, correction radius and failure detection.
- Measure bit-error rate and undetected-error probability separately.
- Do not describe a software simulation as physical volume holography unless optical hardware is used.

This track should be cross-referenced to holographic memory but not conflated with HRR vector binding.

### 3.9 Crystalline Computation Architecture (CCA)

**Search finding:** targeted public-web and repository searches for the exact phrases “Crystalline Computation Architecture,” “lossless logical amplification,” and “pre-Neumann computation” did not identify a clearly matching, citable external paper or an authoritative tracked source in the inspected programme branch. This negative search result is not proof that no source exists; it is a record of the search boundary.

**Known project vocabulary (historical project context, not independently verified publication):**
- pre-Neumann / structure-driven computation;
- crystalline organisation;
- pre-established relationships and transformations;
- lossless logical amplification;
- algebraic reconstruction;
- multidimensional lattice relationships, propagation and reversible transformations.

**Do not invent the CCA algorithm.** Treat these as research questions:
1. What is a crystalline unit and its native state?
2. Is the crystal a graph, periodic lattice, algebraic object, tiling, category of transformations, or a more specific structure?
3. What is the adjacency/relationship object, and can it change?
4. What are the primitive transformations and their composition law?
5. What quantity is amplified, and what is the exact meaning of “lossless”?
6. What is reconstructed from what? Is reconstruction a left inverse, right inverse, bijection, decoder, or algebraic identity?
7. What makes the process pre-Neumann: absence of an instruction stream, computation encoded in structure, or another precise property?
8. What is the smallest finite example where the claimed property can be checked exhaustively?

**Candidate mathematical lenses (not identifications):**
- reversible cellular automata / local bijections;
- graph rewriting and graph dynamical systems;
- group actions and transformation semigroups;
- tensor networks and factor graphs;
- algebraic encodings with explicit reconstruction maps;
- tilings/crystallographic symmetry and periodic structures.

These are candidate tools for interpreting recovered definitions, not claims that CCA is one of these fields.

**K0 exit test:** locate or reconstruct the original definition set; state the objects and maps; give one worked example; prove or exhaustively verify the claimed lossless reconstruction property; only then write K1.

### 3.10 Hexadecimal matrix

**Repository evidence:** current K1 candidate uses 4-bit symbols with Z16 addition/multiplication, matrix operations and separate XOR. Exhaustive symbol-pair tests cover the stated candidate operations.

**Unknown:** whether the original intended hexadecimal matrix uses Z16, GF(16), bit-plane Boolean operations, a custom algebra, or a mixed operator family. The current candidate is explicitly provisional. Search original code, paper notes, examples and expected multiplication tables before promotion.

### 3.11 MCCE (execution service, not necessarily an independent architecture)

MCCE should schedule and execute kernels without redefining their mathematics. Keep native state and operations owned by each kernel. The planner may choose tiling, memory placement, cache-resident blocking, fusion and dispatch, but must preserve declared observable semantics.

For every MCCE plan, record:
- kernel identity/version and semantic contract;
- input/output layout and conversion;
- tile shape and cache assumptions;
- fusion/reuse plan;
- fallback/reference path;
- result hash and correctness comparison;
- CPU, cache topology and ISA.

## 4. Cross-architecture interoperability contract

Do not force all kernels into one universal numeric type. Define adapters as typed maps:

`Adapter : (Architecture_A, Version_A, Domain_A) -> (Architecture_B, Version_B, Domain_B)`

Every adapter documents:
- domain and codomain;
- injective/surjective/bijective status where known;
- exactness or quantization/rounding;
- range and overflow;
- metadata/side information required;
- inverse availability and proof/test;
- deterministic reference vectors.

A K3 composition is valid only if each boundary adapter is explicit. A successful end-to-end result must be checked both against the composed reference and, where possible, against a direct semantic oracle.

## 5. Research and implementation queue

Priority order is based on semantic dependency, not expected speed:

1. **Source recovery sweep:** inspect all MatrixFlow branches, historical commits, docs, issues and artefacts for CCA, hex matrix and Matrix Cylinder; preserve discovered source URLs and commit IDs.
2. **Semantic registry:** machine-readable manifest of each kernel's state algebra, topology, primitive operations, invariants, encoding and maturity.
3. **Independent oracles:** reference implementations for FP4, S60, Z16, GF(16), Boolean planes, six-axis tensors and lattice updates.
4. **K3 adapter contracts:** S60↔FP4; FP4↔lattice; tensor↔lattice; holographic retrieval↔exact payload; wave-optics input/output; reversible storage round-trip.
5. **CCA recovery:** no K1 implementation until the exact mathematical definition is recoverable.
6. **Hex matrix recovery:** compare original examples/tables against the Z16 candidate and alternative GF(16)/custom-algebra candidates.
7. **Cylinder recovery:** compare original coordinate/neighbour rules against the current open-axis/periodic-axis candidate.
8. **Parallel qualification:** x86-64 and ARM64 GitHub runners; speed is recorded but never a correctness gate.

## 6. Bibliography and source register

1. Kari, J. (2005). “Theory of cellular automata: A survey.” *Theoretical Computer Science*, 334(1–3), 3–33. DOI: https://doi.org/10.1016/j.tcs.2004.11.021. Open copy: https://ibisc.univ-evry.fr/~hutzler/Cours/IMBI_MPS/Kari05.pdf
2. Kari, J. (1990). “Reversibility of 2D cellular automata is undecidable.” *Physica D*, 45(1–3), 379–385. DOI: https://doi.org/10.1016/0167-2789(90)90195-U
3. “Reversible computing and cellular automata—A survey” (2008). *Theoretical Computer Science*, 395(1), 101–131. DOI: https://doi.org/10.1016/j.tcs.2008.01.041
4. Plate, T. A. (1995). “Holographic Reduced Representations.” *IEEE Transactions on Neural Networks*, 6(3), 623–641. https://pages.ucsd.edu/~msereno/170/readings/06-Holographic.pdf
5. Kelly, M. A., Blostein, D., & Mewhort, D. J. K. (2013). “Encoding structure in holographic reduced representations.” *Canadian Journal of Experimental Psychology*, 67(2), 79–93. DOI: https://doi.org/10.1037/a0030301
6. Lin, X. et al. (2018). “All-optical machine learning using diffractive deep neural networks.” *Science*, 361(6406), 1004–1008. DOI: https://doi.org/10.1126/science.aat8084. https://arxiv.org/abs/1804.08711
7. Aaboe, A. (2008 online publication). “Babylonian mathematics, astrology, and astronomy.” *The Cambridge Ancient History*. https://www.cambridge.org/core/books/abs/cambridge-ancient-history/babylonian-mathematics-astrology-and-astronomy/57E3BD48E8A7C2B70E7F574733109462
8. Wolfram MathWorld. “Finite Field.” https://mathworld.wolfram.com/FiniteField.html
9. Brent, R. P. “Characterisation of Finite Fields” (lecture notes). https://maths-people.anu.edu.au/~brent/pd/osbornet4.pdf

## 7. Current verified programme baseline

The prior programme branch records:
- Wave 1 run 52926147924 passed five jobs.
- Wave 2 runs 52927536679 and 52927575007 passed twelve x86-64/ARM64 jobs each.
- Wave 3 run 52928466584 passed five jobs.
- Hex matrix and Matrix Cylinder remain provisional K1 candidates.
- CCA remains K0 pending source/algebra recovery.

These run IDs are historical evidence recorded by the programme; new changes must be re-tested. See `docs/architecture/MULTI_ARCHITECTURE_KERNEL_PROGRAMME.md` for the detailed workstream and workflow record.

## 8. Change log

- Initial dossier created from the existing programme inventory and a targeted literature search. It deliberately records the absence of a recovered CCA source as an unresolved research gap, rather than fabricating a paper or a mathematical definition.


## 9. Historical source recovery: three-architecture laboratory

A follow-up inspection recovered the original `experiments/three_architecture/README.md` and `native_benchmark.c` from the historical S60 branch. This materially refines the interpretation of the hex and multidimensional tracks.

The three architectures in that laboratory are three representations of the same small 8-bit computer:

- FP4: two nibbles per byte, packed in a linear buffer.
- Hex matrix: a 4x4 register-nibble matrix and a 16x16 byte-addressed RAM matrix.
- Multidimensional: a 2x2x4 register-nibble tensor and a 2x16x16 RAM-nibble tensor.

All share eight 8-bit registers, 256 byte-addressable memory locations and the same instruction semantics. The native benchmark defines LOADi, LOAD, STORE, ADD, ADD4, VADD4, XOR, CMP, JNZ and HALT. It exhaustively checks all 65,536 byte-pair inputs to ADD4, compares state hashes across representations and checks vector-lane arithmetic.

**Correction:** the current generic `experiments/hex_matrix_kernel/hex_matrix.py` is a separate Z16 algebra/matrix sandbox. It is not a faithful replacement for the historical hex-matrix machine representation. Keep both, but name their contracts separately.

The source-recovery findings are recorded in `docs/architecture/ARCHITECTURE_SOURCE_RECOVERY.md`. A machine-readable registry now exists at `docs/architecture/MATRIXFLOW_KERNEL_SEMANTIC_REGISTRY.json`.

A new independent Python reference model was added:
- `experiments/three_architecture/state_models.py`
- `experiments/three_architecture/test_state_models.py`

It models all three layouts against one canonical 8-bit state and ISA, with exhaustive per-byte register/memory round trips, all 65,536 ADD4 inputs, and canonical packet conversion. A new x86-64/ARM64 GitHub Actions workflow qualifies these semantics:
`.github/workflows/matrixflow-architecture-semantic-qualification.yml`.

## 10. Additional primary research references

- Calderbank, A. R., Daubechies, I., Sweldens, W. & Yeo, B.-L. (1998), “Wavelet Transforms That Map Integers to Integers,” *Applied and Computational Harmonic Analysis* 5(3), 332–369. DOI: https://doi.org/10.1006/acha.1997.0238. This supports exact integer-to-integer lifting transforms when the lifting steps and rounding rules are specified; it does not prove an arbitrary transform is reversible.
- Plate (1991), “Holographic Reduced Representations: Convolution Algebra for Compositional Distributed Representations,” IJCAI, pp. 30–35. https://ijcai.org/proceedings/1991/5. This is the earlier conference presentation of the HRR approach; the 1995 journal paper remains the fuller reference.
- Aaboe's Cambridge chapter identifies the sexagesimal positional system as the backbone of Babylonian mathematics. A further modern historical study, “Three thousand years of sexagesimal numbers in Mesopotamian mathematical texts,” *Archive for History of Exact Sciences*: https://doi.org/10.1007/s00407-019-00221-3.
- For GF(16), a field construction must specify an irreducible degree-four polynomial. One common choice is (x^4+x+1); see the finite-field lecture notes: https://csclub.uwaterloo.ca/~c2kent/LectureNotes/co331-1201/CO331_CKclass.pdf. This reinforces that a 4-bit word does not uniquely define field multiplication.

## 11. Research change log

- Added a machine-readable semantic registry.
- Recovered original three-architecture representation mappings from historical C source.
- Added independent reference models and exhaustive semantic tests.
- Added a dedicated x86-64/ARM64 semantic qualification workflow.
- Corrected the distinction between generic Z16 matrix arithmetic and the historical hex-matrix machine representation.


## 12. Recovered 4D weighted lattice: formal mathematical model

The deeper source sweep establishes a concrete model that can be written independently of implementation details.

Let the global periodic domain be
[
Omega = mathbb{Z}_{L_0}	imesmathbb{Z}_{L_1}	imes
mathbb{Z}_{L_2}	imesmathbb{Z}_{L_3},
]
where each (L_i) is a positive finite extent. Each node state and input is an element of (GF(16)). Let (e_i) be the unit vector for axis (i), and let (w_{i,+}(t), w_{i,-}(t)in GF(16)) be the direction-specific coefficients associated with the tile containing node (v). Then the documented weighted recurrence has the form
[
z_t(v)=s_t(v)+x(v)+
sum_{i=0}^{3}left[
w_{i,+}(t),s_t(v+e_i)+
w_{i,-}(t),s_t(v-e_i)
ight],
]
[
s_{t+1}(v)=operatorname{SBox}(z_t(v)).
]
All coordinates are reduced modulo their corresponding (L_i). Addition and multiplication are in the explicitly selected field (GF(16)=GF(2)[x]/(x^4+x+1)). In characteristic two, field addition is XOR at the bit representation level. The nonlinear S-box is a separate map and must be defined by its exact inverse-affine transform/table.

This formalization is a faithful mathematical summary of the documented Pass 13/14 model, not a claim that every other MatrixFlow architecture uses this recurrence. Coefficient generation, S-box affine constants and bit/plane order must be copied from the source implementation before using this as a serialized interchange contract.

### 12.1 Invariants and tests

- **Domain:** every state and coefficient is a GF(16) element represented by four bits.
- **Topology:** exactly eight neighbours; periodic wrap on all four axes.
- **Operator:** all directional products use the same documented field polynomial and basis.
- **Synchronous semantics:** each next-state buffer is computed from the complete prior-state buffer; no in-place update may expose partially updated neighbours.
- **Determinism:** identical initial state, input, coefficient field and S-box produce identical final state.
- **Oracle:** a scalar global-coordinate implementation independently computes the same recurrence.
- **Representation equivalence:** bit-sliced and byte-per-node implementations must match at every full state checkpoint, not merely a lossy checksum.

### 12.2 Topology/operator separation

The Pass 22 design makes topology (neighbour indices) and operator data (directional GF(16) coefficients) separately addressable. This suggests a clean kernel contract:
[
	ext{Kernel}(	ext{Topology},	ext{OperatorField},	ext{State},	ext{Input})
	o 	ext{NextState}.
]
A topology may be reused with another compatible operator field, but the operator field's domain, direction order and coefficient basis must match the kernel ABI.

### 12.3 Event-driven execution boundary

Pass 23/30 adds exact dirty-tile propagation relative to a common background trajectory. This is not equivalent to a fully event-driven physical circuit: the background system continues to advance synchronously. Any reported sparse work fraction must be labelled as additional perturbed work and must include the cost of background generation, frontier construction, deduplication, overlay storage and result merge in an end-to-end comparison.

## 13. Additional mathematical references verified

- The cellular automata survey by Kari is directly relevant to finite-state local updates, global maps, reversibility and topology. https://doi.org/10.1016/j.tcs.2004.11.021
- Plate's HRR work defines circular-convolution binding and noisy reconstruction; the separate cleanup memory is an essential part of the model, not an optional claim of exact retrieval. https://doi.org/10.1109/72.377968
- Lin et al. describe passive diffractive layers designed collectively and experimentally tested in optical hardware. A MatrixFlow CPU simulation remains a numerical model, not an optical device. https://doi.org/10.1126/science.aat8084
- Calderbank, Daubechies, Sweldens and Yeo show how lifting steps can construct invertible integer-to-integer wavelet transforms. The precise rounding convention and inverse order are part of the transform definition. https://doi.org/10.1006/acha.1997.0238
- Aaboe's account and the later study of three millennia of sexagesimal mathematics support the historical radix-60 model. https://doi.org/10.1007/s00407-019-00221-3
- A finite field of order 16 requires a specified irreducible degree-four polynomial and basis representation; the common (x^4+x+1) representation is one explicit choice. https://mathworld.wolfram.com/FiniteField.html

## 14. Reference machine semantic qualification extension

The independent three-representation reference machine now also covers:
- independent-lane vector ADD4 reads and writes with input gathering before output stores;
- conditional branch taken and not-taken behaviour;
- the full canonical packet round trip.

These extend the earlier exhaustive register/RAM byte round trips and 65,536 ADD4 input-pair checks. The GitHub semantic qualification workflow is rerun on each code change to this reference contract.
