window.SPARK_GUIDE_CHAPTERS.push({
  id: 'glossary',
  group: '硬件算子与工程实战',
  order: 15,
  title: '全站术语速查表（Glossary）',
  shortTitle: '术语速查表 Glossary',
  icon: '📖',
  status: 'ready',
  readingTime: '随时查阅',
  keywords: ['术语', 'glossary', 'CED', 'mHC', 'Sinkhorn', 'CSA2', 'Engram', 'DSpark', 'MTP', 'EAQ', 'EXL3', 'QTIP', 'RHT', 'LDLQ', 'MXFP4', 'MXFP8', 'UE8M0', 'PDL', 'RoCE', 'RadixPrefixCache', 'Concept Cone', 'Biprojection'],
  summary: '按分类筛选、即时过滤的 spark-lang & DeepSeek-V4.1 核心术语字典，覆盖模型结构、量化压缩、去审查、CUDA 硬件与集群通信 28 个高频术语。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">速查字典</span>
      <span class="pill blue">28 个高频核心术语</span>
      <span class="pill green">支持分类筛选与即时过滤</span>
    </div>
    <h1>spark-lang 全站术语速查表（Glossary）</h1>
    <p class="lead">
      读代码或文档遇到陌生缩写（如 <code>mHC</code>、<code>CSA2</code>、<code>EAQ</code>、<code>UE8M0</code>、<code>PDL</code>、<code>Biprojection</code>）时，直接在这里按关键词或分类一秒查清定义与源码归属。
    </p>

    <div class="widget" id="glossaryWidget">
      <div class="widget-head">
        <div class="widget-title">🔍 术语即时过滤与分类浏览器</div>
        <span class="pill blue" id="glossaryCountPill">共 28 条</span>
      </div>
      <div class="widget-controls">
        <input id="glossarySearch" type="text" placeholder="输入缩写或中文关键词，例如: mHC / UE8M0 / 投机 / RDMA..." style="flex:1;min-width:240px;" />
        <div class="tab-bar" id="glossaryCats" style="margin:0;">
          <button class="tab-btn active" data-cat="all">全部</button>
          <button class="tab-btn" data-cat="model">模型架构</button>
          <button class="tab-btn" data-cat="quant">量化与格式</button>
          <button class="tab-btn" data-cat="ablit">去审查</button>
          <button class="tab-btn" data-cat="sys">算子与集群</button>
        </div>
      </div>
      <div class="table-wrap" style="margin:12px 0 0;">
        <table>
          <thead>
            <tr><th style="width:180px;">术语 / 缩写</th><th style="width:112px;">分类</th><th>核心含义与在 spark-lang 中的角色</th><th style="width:118px;">推荐跳转</th></tr>
          </thead>
          <tbody id="glossaryTbody"></tbody>
        </table>
      </div>
    </div>
  `
});
