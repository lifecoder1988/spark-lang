window.SPARK_GUIDE_CHAPTERS.push({
  id: 'containers',
  group: '离线工具与存储底座',
  order: 3,
  title: '二进制容器体系（.spkw/.spko/.spke）',
  shortTitle: '二进制容器与 ABI',
  icon: '📦',
  status: 'ready',
  readingTime: '12 分钟',
  keywords: ['二进制容器', 'spkw', 'spko', 'spke', 'SPKM0001', 'spkw_abi.hpp', 'spkw_io.py', 'spkw_format.cpp', 'mmap', 'POSIX_FADV_DONTNEED', '4096'],
  summary: '讲清楚为什么 spark-lang 要自研 .spkw / .spko / .spke 二进制容器、它们的逐字节结构、Python/C++ 严格 ABI 对齐以及零双份内存流式加载技术。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 02</span>
      <span class="pill blue">Layer 0 ABI + Layer 2 Storage</span>
      <span class="pill green">4096B 页对齐 · 零双倍内存</span>
    </div>
    <h1>二进制容器是什么？<code>.spkw</code> / <code>.spko</code> / <code>.spke</code> 全解析</h1>
    <p class="lead">
      在 <code>spark-lang</code> 中，<strong>二进制容器</strong>是一组自包含、定长头部、4096 字节页对齐的私有二进制文件格式（类似专门为 DGX Spark 统一内存和超低比特量化定制的 GGUF / Safetensors）。
      离线 Python 工具写入它们，在线 C++ 推理引擎按字节级 ABI 直接零拷贝 / 单 Slab 读取它们。
    </p>

    <h2 id="why-custom-containers">1. 为什么不直接加载 HuggingFace Safetensors？</h2>
    <div class="card-grid">
      <div class="card">
        <div class="card-kicker">痛点 01 · 统一内存双倍占用</div>
        <div class="card-title">彻底消除 Page Cache 膨胀</div>
        <p class="card-desc">
          GB10 的 128 GB 是 CPU 与 GPU 共享的统一内存。若用常规库读 100 GiB 文件，Linux 页缓存和 GPU 缓冲会各自占一份（200 GiB 直接 OOM）。自研容器配合流式读取 + 每 256 MiB <code>POSIX_FADV_DONTNEED</code>，保证只驻留 <strong>1 份</strong>。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">痛点 02 · 复合量化三元组</div>
        <div class="card-title">原生表达 EXL3 / MXFP4 / MXFP8</div>
        <p class="card-desc">
          一个 EXL3 权重张量由 <strong><code>data</code>（Trellis 位流）+ <code>scale</code>（FP16 Tile 缩放）+ <code>aux</code>（RHT 随机符号向量 su/sv）</strong> 三段组成。容器的 <code>SpkwTensorEntry</code> 原生把三段偏移绑在同一条记录中。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">痛点 03 · 24,000+ 张量启动速度</div>
        <div class="card-title">4096B 对齐 + 单块 GPU Slab</div>
        <p class="card-desc">
          所有张量均 4096B 页对齐，头部内嵌 <code>world_size / rank / parallel_mode</code> 与完整 <code>config.json</code>。C++ 启动时只做 <strong>1 次大块 <code>cudaMalloc</code></strong> 连续装入，零碎片、零 Python 依赖。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">痛点 04 · 职责解耦与热插拔</div>
        <div class="card-title">主权重 / 去审查 / 记忆表物理分离</div>
        <p class="card-desc">
          把 100 GiB 主权重（<code>.spkw</code>）、几百 MB 去审查补丁（<code>.spko</code>）和 189 GiB NVMe 词表（<code>.spke</code>）拆成独立容器，调参或换版无需重跑数十小时量化。
        </p>
      </div>
    </div>

    <h2 id="four-containers">2. 四种二进制容器一览</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>后缀 / 魔数</th><th>用途</th><th>典型体量</th><th>读写位置</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><code>.spkw</code><br/><code>SPKW0001</code></td>
            <td><strong>单节点主权重容器</strong>（每张卡/每台 Spark 一个文件，如 <code>rank0-ws2.spkw</code>；也用于独立 <code>vision.spkw</code>）</td>
            <td>~98–101 GiB / rank</td>
            <td>写：<code>tools/common/spkw_io.py</code><br/>读：<code>engine/src/spkw_format.cpp</code></td>
          </tr>
          <tr>
            <td><code>.spko</code><br/><code>SPKO0001</code></td>
            <td><strong>Abliteration 去审查 Overlay 侧挂容器</strong>（只含修改后的 <code>wo_b</code> 与可选 <code>shared_experts.w2</code>，2 机/3 机通用）</td>
            <td>~0.5–1.5 GiB</td>
            <td>写：<code>tools/abliterate/overlay_builder.py</code><br/>读：<code>WeightStore::apply_overlay()</code></td>
          </tr>
          <tr>
            <td><code>.spke</code><br/><code>SPKE0001</code></td>
            <td><strong>Engram NVMe 查表容器</strong>（L1 与 L14 各一个，每行 264B 交错存放 FP8 数据 + UE8M0 缩放）</td>
            <td>~94.6 GiB / 层</td>
            <td>写：<code>tools/quantizer/quantize_1214.py</code><br/>读：<code>engine/src/engram/engram.cpp</code></td>
          </tr>
          <tr>
            <td><code>engram_meta.bin</code><br/><code>SPKM0001</code></td>
            <td><strong>Engram 哈希元数据</strong>（24B 头 + 压缩词表映射 <code>int32[vocab]</code> + 层乘子 <code>int64[L×4]</code>）</td>
            <td>~516 KiB</td>
            <td>写：<code>tools/quantizer/export_engram_meta.py</code><br/>读：<code>EngramHasher::load_meta_bin()</code></td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="interactive-layout">3. 交互式逐字节布局浏览器</h2>
    <p>切换下方标签并点击任意区块，查看各容器的精确偏移、字节长度和设计目的（与 <code>engine/include/spark/spkw_abi.hpp</code> 100% 字节一致）：</p>

    <div class="widget" id="containerWidget">
      <div class="tab-bar" id="containerTabs">
        <button class="tab-btn active" data-ctype="spkw">.spkw v1 (主权重)</button>
        <button class="tab-btn" data-ctype="spko">.spko v1 (去审查 Overlay)</button>
        <button class="tab-btn" data-ctype="spke">.spke v1 (Engram NVMe 表)</button>
        <button class="tab-btn" data-ctype="spkm">SPKM0001 (Engram 元数据)</button>
      </div>
      <div id="containerByteBar"></div>
      <div class="widget-output" id="containerDetail">点击上方色块查看该区域的字段定义与字节偏移…</div>
    </div>

    <h2 id="abi-code">4. 核心代码精读：ABI 契约、流式写入与单 Slab 加载</h2>

    <h3>4.1 跨语言字节级对齐（C++ ↔ Python）</h3>
    <p>
      整个仓库的二进制真相唯一定义在 <strong>Layer 0 零依赖头文件</strong> <code>engine/include/spark/spkw_abi.hpp</code>（使用 <code>#pragma pack(push, 1)</code> + <code>static_assert</code> 锁死 64B Header 和 176B Entry），
      Python 侧 <code>tools/common/spkw_io.py</code> 用完全等价的 <code>struct</code> 格式串（<code>&lt;8sIIIIIIQQQQ</code> 等）并加 <code>assert struct.calcsize(...)</code> 双重校验：
    </p>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/include/spark/spkw_abi.hpp · L27-L56 &amp; L82-L85</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>#pragma pack(push, 1)
struct SpkwHeader {             // 严格 64 字节
    char     magic[8];          // "SPKW0001"
    uint32_t version;           // 1
    uint32_t world_size;        // 2 或 3
    uint32_t rank;              // 当前节点编号 0..world_size-1
    uint32_t parallel_mode;     // SINGLE=0, TP_EP_2X=1, EP_3X=2
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t config_json_offset;// 固定从 64 开始
    uint64_t config_json_len;
    uint64_t table_offset;      // 4096B 对齐后的目录表偏移
    uint64_t data_offset;       // 4096B 对齐后的张量数据区起始偏移
};

struct SpkwTensorEntry {        // 严格 176 字节，支持 8 种 TensorDType
    char     name[80];          // 规范化张量名（如 layers.0.ffn.experts.3.w1.weight）
    uint32_t dtype;             // FP32/BF16/FP16/MXFP8_UE8M0/MXFP4_UE8M0/EXL3_TRELLIS/...
    uint32_t ndims;
    int64_t  shape[4];
    uint32_t bpw_x100;          // 275 表示 2.75 bpw，425 表示 MXFP4(4.25 bpw)
    uint32_t flags;             // bit 0: has_rht_signs
    uint64_t data_offset,  data_bytes;
    uint64_t scale_offset, scale_bytes;
    uint64_t aux_offset,   aux_bytes;   // EXL3 的 RHT 符号向量 su, sv
};
#pragma pack(pop)
static_assert(sizeof(SpkwHeader) == 64);
static_assert(sizeof(SpkwTensorEntry) == 176);</code></pre>
    </div>

    <h3>4.2 Python 端：<code>StreamingSpkwWriter</code> 如何以 &lt; 2 GiB 内存写出 200+ GiB 文件？</h3>
    <p>查看 <code>tools/common/spkw_io.py:L160-L287</code>，核心是<strong>两阶段预留 + 原子落盘</strong>：</p>
    <ol>
      <li><strong>预留头部与定长目录槽</strong>：打开 <code>*.spkw.tmp</code>，按 <code>max_entries * 176</code> 直接把文件指针跳到 <code>data_off</code> 开始写数据，不在 Python 内存里积攒张量字节。</li>
      <li><strong>边写边驱逐页缓存</strong>：每累计写出 <code>256 MiB</code> 调用 <code>fdatasync + os.posix_fadvise(POSIX_FADV_DONTNEED)</code>（<code>L199-L218</code>），避免统一内存被脏页写满。</li>
      <li><strong>收尾回填与原子替换</strong>：全部写完后再 <code>seek(0)</code> 写入 Header、<code>seek(table_off)</code> 写入完整目录表，最后 <code>os.replace(.tmp, path)</code>，确保即使中途崩溃也不会留下损坏的半成品。</li>
    </ol>

    <h3>4.3 C++ 端：<code>WeightStore</code> 单 Slab 流式加载 &amp; <code>.spko</code> 安全热熔</h3>
    <p>查看 <code>engine/src/spkw_format.cpp</code>，重点看两个函数：</p>
    <ul>
      <li><strong><code>WeightStore::load_spkw()</code>（<code>L133-L450</code>）</strong>：
        先严格校验每个 Tensor 的越界范围（<code>check_file_range</code>），接着统计总需字节并申请<strong>一整块连续 GPU 内存（Single Slab）</strong>，用 <code>pread</code> 流式灌入 + 每 256 MiB 驱逐 Linux 页缓存。
        更巧妙的是，它在加载时按需完成<strong>运行期透明切分</strong>（例如 2× Spark 自动切分 <code>shared_experts</code>、多机切分 <code>engram.wkv</code>、3× Spark 按 Attention Group 切分 <code>wq/wo</code>），无需重新生成权重文件。
      </li>
      <li><strong><code>WeightStore::apply_overlay()</code>（<code>L637-L790</code>）</strong>：
        加载 <code>.spko</code> 时做<strong>三重硬防御</strong>：① 校验 <code>meta_json</code> 中的 <code>kl_divergence ≤ 0.02</code>（超标直接拒绝加载）；② 白名单校验 <code>is_allowed_spko_tensor()</code>（<code>L56-L67</code>），只允许覆盖 <code>layers.{L}.attn.wo_b.weight</code> 和 <code>shared_experts.w2.weight</code>，严禁触碰 <code>mtp.*</code> 或路由 MoE；③ 拷贝进 GPU 后由 RAII <code>OverlayCleanupGuard</code> 立即 <code>munmap</code> 并驱逐页缓存，前向推理<strong>零额外算子、零延迟损耗</strong>。
      </li>
    </ul>
  `
});
