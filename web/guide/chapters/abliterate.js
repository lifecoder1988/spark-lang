window.SPARK_GUIDE_CHAPTERS.push({
  id: 'abliterate',
  group: '离线工具与存储底座',
  order: 5,
  title: 'Abliterate 正交化去审查全解',
  shortTitle: 'Abliterate 原理与代码',
  icon: '🧭',
  status: 'ready',
  readingTime: '14 分钟',
  keywords: ['abliterate', '去审查', '正交化', 'Concept Cone', 'Biprojection', 'Norm-Preserving', 'wo_b', 'KL', 'spko', 'orthogonalize', 'stream_abliterate'],
  summary: '深入解读 Norm-Preserving Concept-Cone Abliteration：如何定位多方向拒绝锥、用双投影保护代码/数学智力、逐列保范修改 wo_b 并通过 KL ≤ 0.02 熔断生成零开销 .spko。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 04</span>
      <span class="pill purple">Norm-Preserving Concept-Cone</span>
      <span class="pill green">KL ≤ 0.02 硬守护 · 0 tok/s 损耗</span>
    </div>
    <h1>Abliterate 去审查：数学原理、保智机制与代码精读</h1>
    <p class="lead">
      <strong>Abliteration</strong>（直译“方向消融”）是一种免微调的机械可解释性技术：它找出模型内部触发“拒绝回答”的残差流子空间，从权重中把这个方向<strong>正交剔除</strong>。
      <code>spark-lang</code> 实现了升级版的 <strong>Norm-Preserving Biprojected Concept-Cone Abliteration</strong>，把产物封装成独立侧挂的 <code>.spko</code> 文件——2 机/3 机共用、零推理开销、智力退化严格锁死在 <code>KL ≤ 0.02</code>。
    </p>

    <h2 id="why-only-wob">1. 为什么只改 <code>wo_b</code>，绝不动路由 MoE 和 MTP？</h2>
    <div class="callout amber">
      <div class="callout-title">🎯 精准手术刀原则（ADR-0004 &amp; abliteration/rules.md）</div>
      <ul>
        <li><strong>作用靶点</strong>：仅修改中后层 Attention 的输出投影矩阵 <code>layers.{L}.attn.wo_b.weight</code>（如 <code>L10..L35</code>，尺寸 <code>[5120, 8192]</code>）以及可选的 <code>shared_experts.w2.weight</code>。因为 <code>wo_b</code> 直接把注意力结果写回残差流，阻断它在“拒绝方向”上的写入即可从根源消除拒绝激活。</li>
        <li><strong>绝不碰 543.58B 路由 MoE</strong>：既避免了与 2× Spark EXL3 量化强耦合（调一次 <code>alpha</code> 不用重跑几十小时量化），也保护了海量专家承载的领域知识。</li>
        <li><strong>严禁触碰 <code>mtp.*</code>（DSpark 投机头）</strong>：尤其是 <code>mtp.2.confidence_head.proj</code>，一旦改动会破坏投机解码接受率。C++ 加载器 <code>is_allowed_spko_tensor()</code> 在底层做了白名单硬拦截。</li>
      </ul>
    </div>

    <h2 id="three-math-pillars">2. 核心数学原理：三大升级解决朴素去审查的“变傻”问题</h2>
    <p>开源社区早期的 Naive Abliteration 往往会让强推理模型变傻、复读或长文崩坏。<code>tools/abliterate/orthogonalize.py</code> 用三项关键数学技术彻底修复了这个问题：</p>

    <div class="diagram-box">
      <div class="diagram-title">Concept-Cone + Biprojection + Norm-Preserving 三步算法</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">01 · 对照提取</div>
          <div class="step-title">双语 + 双模式激活差</div>
          <div class="step-desc">收集结构对齐的拒绝/良性提示对（中英各 24 对，含 <code>thinking=False/True</code>）在目标层注意力后的残差流激活差 <code>Δ = H_ref - μ_ben</code>。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">02 · 智力保护（双投影）</div>
          <div class="step-title">Biprojection QR 剔除</div>
          <div class="step-desc">先用代码/数学/JSON 工具调用提示词（<code>PRESERVE_PROMPTS</code>）算保护子空间 <code>Q_prot</code>，把 <code>Δ</code> 中与智力重合的分量正交减掉，再 SVD 取前 <code>k</code> 维拒绝锥 <code>Q</code>。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">03 · 稳定 mHC 动力学</div>
          <div class="step-title">逐列保范正交投影</div>
          <div class="step-desc">从 <code>wo_b</code> 减去 <code>α·Qᵀ(Q·W)</code> 后，把每一列重新缩放回原始 L2 范数（相对漂移 <code>&lt; 1e-4</code>），再重编码回 MXFP8。</div>
        </div>
      </div>
    </div>

    <div class="formula-box">
      # 1. 双投影（Biprojection）：从拒绝激活差 Δ 中剔除代码/数学/良性均值保护子空间 Q_prot<br/>
      Δ_clean = Δ - (Δ · Q_prot) · Q_protᵀ<br/>
      Q       = TopK_SVD(Δ_clean)   ∈ ℝ^{k × D}    (满足 Q · Qᵀ = I_k，典型 k = 1 或 2)<br/><br/>
      # 2. 保范正交投影（Norm-Preserving Orthogonalization，逐列恢复 L2 范数）<br/>
      W'      = W - α · Qᵀ (Q · W)<br/>
      W''_{:,j} = W'_{:,j} · ( ‖W_{:,j}‖₂ / (‖W'_{:,j}‖₂ + ε) )<br/><br/>
      # 3. 为什么必须“按列”而不是“按行”缩放？<br/>
      因为 W ∈ ℝ^{D_out × D_in} 的每一列 W_{:,j} 本身是残差流空间 ℝ^{D_out} 中的向量！<br/>
      当 α = 1 时，Q · W'_{:,j} = 0；给整列乘一个标量后，Q · W''_{:,j} 依然严格等于 0，<br/>
      同时精确维持了残差流幅度，绝不破坏 DeepSeek-V4.1 的 4-stream mHC Sinkhorn 尺度平衡！
    </div>

    <div class="widget" id="ablitWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：直观对比「朴素消融」与「保范正交投影」</div>
        <span class="pill purple">对应 orthogonalize.py:L97-L136</span>
      </div>
      <div class="widget-controls">
        <label>消融强度 α：<strong id="ablitAlphaVal">0.85</strong></label>
        <input id="ablitAlphaSlider" type="range" min="0" max="1" step="0.05" value="0.85" />
        <label>列向量与拒绝方向夹角：<strong id="ablitAngleVal">40°</strong></label>
        <input id="ablitAngleSlider" type="range" min="10" max="85" step="5" value="40" />
      </div>
      <div class="widget-output" id="ablitWidgetOut"></div>
    </div>

    <h2 id="ablit-code-walkthrough">3. 核心源码逐段精读</h2>

    <h3>3.1 数学核心：<code>tools/abliterate/orthogonalize.py</code></h3>
    <ul>
      <li><code>extract_refusal_cone()</code>（<code>L41-L95</code>）：实现 Wollschläger et al. (ICML 2025) 的多方向 Concept Cone。把 <code>preserve_basis</code> 和 <code>mu_benign</code> 拼成矩阵做 QR 正交化得到 <code>q_prot</code>，先剔除保护子空间，再做 SVD 按能量阈值（默认 <code>0.85</code>，上限 <code>max_k=3</code>）选出正交基 <code>Q</code>。</li>
      <li><code>norm_preserving_orthogonalize()</code>（<code>L97-L136</code>）：支持 1D 向量或 2D Cone 基，用 FP64 执行投影与逐列范数恢复，返回修改后权重与 <code>max_col_norm_rel_drift</code>。</li>
      <li><code>quantize_mxfp8_ue8m0()</code>（<code>L180-L197</code>）：纯 NumPy 精确实现 <code>E4M3FN</code>（max=448）+ <code>UE8M0</code> <code>[32, 32]</code> 块缩放编码，确保重打包进 <code>.spko</code> 后与推理引擎 MXFP8 算子零格式偏差。</li>
      <li><code>compute_kl_divergence()</code> &amp; <code>select_safe_alpha()</code>（<code>L208-L239</code>）：计算 <code>KL(P_base || P_mod)</code>，只接受严格低于阈值 <code>0.02</code> 的 <code>alpha</code>。</li>
    </ul>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">Python</span> tools/abliterate/orthogonalize.py · L124-L136</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>orig_norms = np.linalg.norm(w, axis=0, keepdims=True)
# 残差空间内做多方向（或秩-1）子空间剔除：W' = W - alpha * Q^T (Q W)
proj = q.T @ (q @ w)
w_new = w - float(alpha) * proj

if preserve_col_norm:
    new_norms = np.linalg.norm(w_new, axis=0, keepdims=True)
    scale = np.where(new_norms &gt; 1e-12, orig_norms / (new_norms + 1e-12), 1.0)
    w_new = w_new * scale

final_norms = np.linalg.norm(w_new, axis=0, keepdims=True)
rel_drift = float(np.max(np.abs(final_norms - orig_norms) / (orig_norms + 1e-12)))
return w_new.astype(np.float32), rel_drift</code></pre>
    </div>

    <h3>3.2 单机 15 GiB 跑 763B 精确寻优：<code>tools/abliterate/stream_abliterate.py</code></h3>
    <p>
      哪怕只有 1 台 128 GB Spark（还与其它服务共存），也能对 763B 原版无损模型跑完精确去审查，奥秘在于<strong>逐层流式前向 + 单趟多候选并行 Sweep</strong>（见文件头说明 <code>L1-L22</code>）：
    </p>
    <ol>
      <li><strong>Pass 1（<code>L0..L39</code> + <code>norm</code> + <code>head</code>）</strong>：每次只从 NVMe 加载 1 层进 GPU（峰值 ~15 GiB），用按需 <code>pread</code> 查 Engram；记录 <code>CONTRASTIVE_PAIRS_EN/ZH</code> 与 <code>PRESERVE_PROMPTS</code> 的激活，同时在进入 <code>layer_start</code> 时为留出验证集 <code>EVAL_KL_PROMPTS</code> / <code>EVAL_REFUSAL_PROMPTS</code> 打快照，并算好原版基准 logits <code>P_base</code>。</li>
      <li><strong>提取每层拒绝锥</strong>：计算秩-1 与秩-2 Concept Cone，正交剥离保护子空间。</li>
      <li><strong>单趟多候选 Sweep（<code>L{layer_start}..L39</code>）</strong>：每层只从磁盘读 <strong>1 次</strong>，在内存中并行测试全部 <code>(cone_rank, alpha)</code> 组合（含 MXFP8 重构量化误差！），直接测出真实 <code>KL(P_base || P_mod)</code> 与 <code>REFUSAL_PREFIX_STRINGS</code> 拒绝前缀概率降幅。</li>
      <li><strong>自动定稿并输出</strong>：通过 <code>tools/abliterate/overlay_builder.py</code> 校验每层 <code>rel_drift &lt; 1e-4</code> 与 <code>kl_measured ≤ 0.02</code>，写出 <code>ablit_1214.spko</code> + <code>.report.json</code>。</li>
    </ol>

    <h3>3.3 在线加载零开销热插拔：<code>engine/src/spkw_format.cpp:L637</code></h3>
    <p>
      推理启动时加上 <code>--overlay ablit_1214.spko</code> 即可生效，去掉该参数立刻还原官方原版。
      在 2× Spark TP 模式下，如果 <code>wo_b</code> 按列切分，<code>WeightStore::apply_overlay()</code> 还会自动按当前 <code>rank</code> 切片融合，因此<strong>同一份 <code>.spko</code> 文件在 2 机与 3 机上完全通用</strong>。
    </p>
  `
});
