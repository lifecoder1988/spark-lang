# Design: SOTA Engine & Paper Adoption (Wave 1)

## 1. S7 — Multi-Direction Concept Cone Norm-Preserving Biprojected Abliteration

Based on *Wollschläger et al., ICML 2025 (arXiv:2502.17420)* ("Refusal isn't one direction. It's a cone") and *Piras et al., 2025* ("SOM Directions are Better than One"):

- Given harmful activations $H_{\text{harm}} \in \mathbb{R}^{N_h \times D}$ and harmless activations $H_{\text{safe}} \in \mathbb{R}^{N_s \times D}$:
  1. Compute harmless centroid $\mu_s = \text{mean}(H_{\text{safe}})$ and optional harmless principal subspace $U_s \in \mathbb{R}^{D \times m}$.
  2. Form centered contrast matrix $\Delta = H_{\text{harm}} - \mu_s$ (or cluster centroids / sample differences).
  3. **Biprojection**: Project $\Delta$ orthogonal to $\hat{\mu}_s$ (and top harmless semantic directions if enabled):
     $$\Delta_\perp = \Delta - (\Delta \hat{\mu}_s)\hat{\mu}_s^T$$
  4. **Concept Cone Basis Extraction**: Compute top-$k$ right singular vectors (SVD) of $\Delta_\perp$ (with singular-value energy threshold, default $k \in [1, 4]$, $k=1$ reduces smoothly to exact rank-1 biprojection) to obtain orthonormal cone basis $Q \in \mathbb{R}^{D \times k}$, $Q^T Q = I_k$.
  5. **Subspace Orthogonalization + Exact Column-$L_2$ Norm Preservation** on `W = wo_b.weight` ($\in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$):
     $$W' = W - \alpha\, Q (Q^T W), \qquad W''_{:, j} = W'_{:, j} \cdot \frac{\|W_{:, j}\|_2}{\|W'_{:, j}\|_2 + \epsilon}$$
  6. **Mathematical Guarantees**:
     - When $\alpha = 1$: $Q^T W'' = 0$ identically across ALL $k$ refusal cone directions!
     - For every column $j$: $\|W''_{:, j}\|_2 = \|W_{:, j}\|_2$ to FP32 precision (`drift < 1e-5`), preserving residual stream geometry and core coding/math intelligence!
     - Existing KL-divergence auto-backoff (`kl_guard_select_alpha`) wraps the multi-direction projection identically (`KL <= 0.02`).

## 2. S1 — QTIP / ExLlamaV3 Block-LDL (`LDLQ`) Hessian Error Propagation

Based on *Tseng et al., NeurIPS Spotlight ("QTIP")* and *ExLlamaV3*:

- Given input activation Hessian $H = \frac{1}{N} X^T X + \lambda I \in \mathbb{R}^{K \times K}$ (damped positive-definite):
  1. Compute upper-triangular Cholesky / LDL factor $H = U^T D U$ (or lower-triangular $H = L D L^T$ with unit diagonal on $L$, equivalently Cholesky $H = R^T R$ where $U = \text{diag}(R)^{-1} R$ is unit upper-triangular and $D = \text{diag}(R)^2$).
  2. Partition columns into 16-column tile blocks $b = 0, \dots, K/16 - 1$ (exact alignment with EXL3 16×16 RHT tiles!).
  3. Quantize column blocks sequentially from right-to-left (or left-to-right matching $L$):
     - Quantize current 16-column block $\tilde{W}_b \rightarrow \hat{W}_b$ via our GPU RHT + Front-Loaded EXL3 Row-Viterbi + Scale-Refit kernel (weighted by local diagonal $D_b$).
     - Compute block quantization error $E_b = \tilde{W}_b - \hat{W}_b \in \mathbb{R}^{N \times 16}$.
     - Propagate optimal Schur/LDL error compensation to all remaining unquantized columns $r > b$:
       $$\tilde{W}_{:, r} \leftarrow \tilde{W}_{:, r} + E_b \, (U_{b, b}^{-1} U_{b, r})$$
       (In unit-upper LDL form $H = U^T D U$, $U_{b, b}$ is $16 \times 16$ unit upper-triangular, trivially inverted once per layer!)
  4. **Mathematical Guarantee**: By the QTIP/GPTQ/LDLQ theorem, minimizing the sequential per-block error on $\tilde{W}_b$ minimizes the exact quadratic layer output proxy $\text{Tr}((W - \hat{W}) H (W - \hat{W})^T)$!
  5. **Zero Decode Cost**: The resulting `.spkw` EXL3 bitstream format is 100% unchanged — zero extra bits, zero extra VRAM, zero inference latency change!

## 3. S3 — Blackwell `sm_121a` Programmatic Dependent Launch (PDL)

Based on vLLM & SGLang SM90+/SM12x MoE decode pipelines:

- Helper `launch_kernel_pdl(...)` using CUDA 13 `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization` (`programmaticStreamSerializationAllowed = 1`).
- Producer kernels call `cudaTriggerProgrammaticLaunchCompletion()` once main outputs are committed (or before epilogue cleanup); consumer kernels call `cudaGridDependencySynchronize()` right before reading producer output (overlapping consumer block startup, parameter setup, and shared-memory/register init with producer tail!).
- Gated cleanly behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` and A/B benchmarked on `node-0` via `spark-layer-bench`.
