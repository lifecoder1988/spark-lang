window.SPARK_GUIDE_CHAPTERS.push({
  id: 'vision',
  group: '硬件算子与工程实战',
  order: 14,
  title: '多模态 Vision 编码器与图像流隔离',
  shortTitle: '多模态 Vision 与图像流',
  icon: '🖼',
  status: 'ready',
  readingTime: '10 分钟',
  keywords: ['Vision', 'ViT', 'Aligner', 'vision.spkw', 'vision_encoder', 'vision_kernels', 'image_mask', 'ImageInput', 'plan_image_grid', 'ZLIB'],
  summary: '拆解 spark-lang 零外部依赖的多模态视觉管线：内置 PNG/JPEG/BMP 解码、动态网格规划、独立 vision.spkw 侧挂加载、32 层 ViT + 3×3 Aligner 与贯穿全引擎的 image_mask 隔离机制。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 13</span>
      <span class="pill blue">32-Layer ViT + 3×3 Aligner</span>
      <span class="pill green">独立 vision.spkw 侧挂 · 零 Python 依赖</span>
    </div>
    <h1>多模态 Vision 编码器与 <code>image_mask</code> 全链路隔离</h1>
    <p class="lead">
      <code>DeepSeek-V4.1-Flash-1214</code> 是原生多模态模型。<code>spark-lang</code> 把视觉权重独立成可选侧挂文件 <code>vision.spkw</code>
      （纯文本部署完全不占那 ~1.1 GiB 内存），并在 C++ 引擎内从 Base64/PNG/JPEG 解码一路做到 32 层 ViT GPU 前向编码。
    </p>

    <h2 id="vision-pipeline">1. 一张图片如何变成 LLM 残差流里的 Token？</h2>
    <div class="diagram-box">
      <div class="diagram-title">多模态图像预处理 → 编码 → 注入 LLM 流水线（vision.hpp / vision_encoder.cpp）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">01 · 图像解码</div>
          <div class="step-title">decode_image_url</div>
          <div class="step-desc">Rank 0 解析 OpenAI <code>image_url</code>（Base64 Data URI），内建解码器直接把 PNG（通过 <code>spark_model</code> 私有链接的 ZLIB）、JPEG、BMP、PPM 解成 <code>RgbImage</code>。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">02 · 网格规划与切块</div>
          <div class="step-title">plan_image_grid</div>
          <div class="step-desc">精确对齐官方 <code>image_processor.py</code> 计算最佳 <code>(n_vit_h, n_vit_w)</code> 与 Aligner 下采样后网格 <code>(n_llm_h, n_llm_w)</code>，构造 BF16 Patch 与 <code>types</code> 数组（含 <code>START / IMAGE / NEWLINE / END</code>）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">03 · 跨机同步</div>
          <div class="step-title">serialize_images</div>
          <div class="step-desc">Rank 0 打包 <code>ImageInput</code> 随 <code>CtrlHeader</code> 一起发给所有 Worker 节点，确保多机收到比特一致的图像 Patch。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">04 · GPU 视觉编码</div>
          <div class="step-title">32 层 ViT + 3×3 Aligner</div>
          <div class="step-desc"><code>VisionEncoder::encode()</code> 在 GPU 上跑完 32 层 ViT + 3×3 空间压缩 Aligner，产出 <code>[n_llm_h × n_llm_w, 5120]</code> BF16 特征，原位替换文本占位 Embedding！</div>
        </div>
      </div>
    </div>

    <h2 id="image-mask-rules">2. 关键工程细节：<code>image_mask</code> 在主干里的四处“隔离红线”</h2>
    <p>图像 Token 混入文本序列后，绝不能被当成普通文本 Token 一视同仁。阅读源码时你会看到 <code>image_mask_dev</code> / <code>image_mask_history_</code> 贯穿了四个关键节点：</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>模块</th><th>对图像 Token 的特殊处理</th><th>源码位置</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Engram N-gram 哈希</strong></td>
            <td>遇到 <code>image_mask != 0</code> 立刻将 <code>blocked = true</code>，把图像位置当作 <code>pad_id</code> 边界阻断，<strong>禁止跨图像拼接文本 N-gram</strong>！</td>
            <td><code>engine/src/engram/engram.cpp:L717-L725</code></td>
          </tr>
          <tr>
            <td><strong>Engram GPU 门控注入</strong></td>
            <td><code>engram_gate_inject_kernel</code> 入口第一行 <code>if (image_mask &amp;&amp; image_mask[s] != 0) return;</code>，视觉 Token 直接跳过文本记忆注入。</td>
            <td><code>engine/src/kernels/csa2_attn.cu:L858</code></td>
          </tr>
          <tr>
            <td><strong>MoE 路由视觉偏置</strong></td>
            <td>视觉 Token 路由打分支持专属 <code>gate_bias_vl</code>，引导图像特征走向擅长视觉理解的专家子集。</td>
            <td><code>engine/src/model/model_layers.cpp:L575</code></td>
          </tr>
          <tr>
            <td><strong>RadixCache 与 CUDA Graph</strong></td>
            <td>含图像请求自动关闭 <code>use_radix</code>（<code>model_generate.cpp:L100</code>）与分段 Decode Graph（<code>model_layers.cpp:L1416</code>），确保图文混排 Prefill 零缓存污染。</td>
            <td><code>model_generate.cpp:L100</code><br/><code>model_layers.cpp:L1416</code></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="callout green">
      <div class="callout-title">💡 为什么要单独设计 <code>--vision-spkw</code> 侧挂加载？</div>
      查看 <code>WeightStore::load_extra_spkw()</code>（<code>spkw_format.hpp:L46</code>）与 <code>quantize_1214.py:L93-L98</code>：
      主干 <code>rank*.spkw</code> 已经被 104 GiB 权重红线卡得很紧，把 <code>vision.* / aligner.* / image_start / image_end / image_newline</code>
      独立打包成约 1.1 GiB 的 <code>vision.spkw</code>，既可以让纯文本服务省下 1.1 GiB 宝贵 KV 空间，又能让 2× EXL3 和 3× MXFP4 共用同一份无损视觉权重！
    </div>
  `
});
