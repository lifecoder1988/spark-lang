(function () {
  const chapters = (window.SPARK_GUIDE_CHAPTERS || []).slice().sort((a, b) => a.order - b.order);
  const STORAGE_KEY = 'spark_guide_completed_v1';
  const THEME_KEY = 'spark_guide_theme_v1';

  const els = {
    nav: document.getElementById('chapterNav'),
    article: document.getElementById('articleRoot'),
    footer: document.getElementById('articleFooter'),
    toc: document.getElementById('tocNav'),
    progressBar: document.getElementById('readProgress'),
    studyProgressText: document.getElementById('studyProgressText'),
    searchInput: document.getElementById('searchInput'),
    searchResults: document.getElementById('searchResults'),
    themeToggle: document.getElementById('themeToggle'),
    menuToggle: document.getElementById('menuToggle'),
    sidebar: document.getElementById('sidebar'),
  };

  let completed = new Set();
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
    if (Array.isArray(saved)) completed = new Set(saved);
  } catch (_) {}

  function saveCompleted() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify([...completed]));
    } catch (_) {}
  }

  // Theme init
  const savedTheme = localStorage.getItem(THEME_KEY) || 'dark';
  document.documentElement.setAttribute('data-theme', savedTheme);
  els.themeToggle.textContent = savedTheme === 'dark' ? '☀' : '☾';

  els.themeToggle.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem(THEME_KEY, next);
    els.themeToggle.textContent = next === 'dark' ? '☀' : '☾';
  });

  els.menuToggle.addEventListener('click', () => {
    els.sidebar.classList.toggle('open');
  });

  function updateStudyBadge() {
    const readyChapters = chapters.filter((c) => c.status === 'ready');
    const doneCount = readyChapters.filter((c) => completed.has(c.id)).length;
    els.studyProgressText.textContent = `${doneCount} / ${readyChapters.length} 已读`;
  }

  function renderSidebar(activeId) {
    const groups = [];
    const seen = new Map();
    for (const ch of chapters) {
      if (!seen.has(ch.group)) {
        const g = { label: ch.group, items: [] };
        seen.set(ch.group, g);
        groups.push(g);
      }
      seen.get(ch.group).items.push(ch);
    }

    els.nav.innerHTML = groups
      .map(
        (g) => `
      <div class="nav-group">
        <div class="nav-group-label">${g.label}</div>
        ${g.items
          .map((ch) => {
            const isDone = completed.has(ch.id);
            const badge =
              ch.status === 'planned'
                ? '<span class="nav-status planned">规划</span>'
                : isDone
                  ? '<span class="nav-status done">✓</span>'
                  : '<span class="nav-status ready">精读</span>';
            return `
              <a class="nav-item ${ch.id === activeId ? 'active' : ''}" href="#${ch.id}">
                <span class="nav-item-left">
                  <span>${ch.icon}</span>
                  <span class="nav-item-text">${ch.shortTitle}</span>
                </span>
                ${badge}
              </a>`;
          })
          .join('')}
      </div>`
      )
      .join('');
  }

  function buildToc() {
    const headings = Array.from(els.article.querySelectorAll('h2[id], h3[id]'));
    if (headings.length === 0) {
      els.toc.innerHTML = '<div style="font-size:12px;color:var(--text-dim)">本页无子目录</div>';
      return;
    }
    els.toc.innerHTML = headings
      .map(
        (h) =>
          `<a href="javascript:void(0)" data-target="${h.id}" class="${h.tagName === 'H3' ? 'toc-h3' : ''}">${h.textContent}</a>`
      )
      .join('');

    els.toc.querySelectorAll('a[data-target]').forEach((a) => {
      a.addEventListener('click', () => {
        const target = document.getElementById(a.dataset.target);
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    });
  }

  function bindCopyButtons() {
    els.article.querySelectorAll('[data-copy]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const code = btn.closest('.code-card').querySelector('pre code').textContent;
        navigator.clipboard?.writeText(code);
        const old = btn.textContent;
        btn.textContent = '已复制 ✓';
        setTimeout(() => (btn.textContent = old), 1400);
      });
    });
  }

  function bindInternalCards() {
    els.article.querySelectorAll('[data-goto]').forEach((card) => {
      card.addEventListener('click', () => {
        location.hash = '#' + card.dataset.goto;
      });
    });
  }

  // ---- Interactive Widgets ----
  function initEngramWidget() {
    const input = document.getElementById('engramTokensInput');
    const headsSel = document.getElementById('engramHeadsSelect');
    const runBtn = document.getElementById('engramRunBtn');
    const out = document.getElementById('engramWidgetOut');
    if (!input || !out) return;

    // Deterministic synthetic hash mirrors engram.cpp:L708-L745 (rolling XOR + prime mod + offset)
    const mults = [1315423911n, 2654435761n, 2246822519n, 3266489917n];
    const basePrimes = [
      16000001n, 16000033n, 16000057n, 16000061n, 16000081n, 16000129n, 16000147n, 16000157n,
      16000171n, 16000181n, 16000193n, 16000211n, 16000219n, 16000229n, 16000243n, 16000267n,
      16000273n, 16000297n, 16000319n, 16000339n, 16000357n, 16000373n, 16000387n, 16000409n,
    ];

    function foldToken(tok) {
      const norm = tok.trim().toLowerCase().replace(/\s+/g, ' ');
      let h = 2166136261;
      for (let i = 0; i < norm.length; i++) {
        h ^= norm.charCodeAt(i);
        h = Math.imul(h, 16777619) >>> 0;
      }
      return { norm, cid: h % 99092 };
    }

    function compute() {
      const rawTokens = input.value.trim().split(/\s+/).filter(Boolean);
      const nHeads = parseInt(headsSel.value, 10) || 8;
      if (rawTokens.length === 0) {
        out.textContent = '请输入至少 1 个词（以空格分隔）。';
        return;
      }
      const folded = rawTokens.map(foldToken);
      const pos = folded.length - 1;
      const lines = [];
      lines.push(`1) 词表归一化折叠 (99,092 桶):`);
      lines.push(
        '   ' + folded.map((f, i) => `[t${i}] "${rawTokens[i]}" -> "${f.norm}" (cid=${f.cid})`).join(' | ')
      );
      lines.push('');
      lines.push(`2) 以最后一个位置 t${pos} ("${folded[pos].norm}") 计算 2/3/4-gram 滚动 XOR 哈希 (n_heads=${nHeads}):`);

      let rolling = BigInt(folded[pos].cid) * mults[0];
      let offsetAcc = 0n;
      let col = 0;
      const sampleRows = [];
      for (let shift = 1; shift < 4; shift++) {
        const idx = pos - shift;
        const cid = idx >= 0 ? folded[idx].cid : 2; // pad_id = 2
        const label = idx >= 0 ? `"${folded[idx].norm}"` : '<PAD>';
        rolling = rolling ^ (BigInt(cid) * mults[shift]);
        const headIds = [];
        for (let h = 0; h < nHeads; h++) {
          const p = basePrimes[col];
          let rem = rolling % p;
          if (rem < 0n) rem += p; // Python % semantics
          const rowId = rem + offsetAcc;
          offsetAcc += p;
          col++;
          if (h < 3) headIds.push(`h${h}->row#${rowId}`);
          if (sampleRows.length < 2) sampleRows.push({ ngram: shift + 1, head: h, rowId });
        }
        lines.push(`   ${shift + 1}-gram (混入 ${label}, cid=${cid}): ${headIds.join(', ')}${nHeads > 3 ? `, ... (共 ${nHeads} 头)` : ''}`);
      }
      lines.push('');
      lines.push(`3) .spke 磁盘字节定位 (data_offset=4096, row_stride=264 B = 256 FP8 + 8 UE8M0):`);
      for (const s of sampleRows) {
        const byteOff = 4096n + s.rowId * 264n;
        const aligned4k = byteOff & ~4095n;
        const inPage = byteOff - aligned4k;
        const readLen = inPage + 264n <= 4096n ? 4096 : 8192;
        lines.push(
          `   [${s.ngram}-gram h${s.head}] row=${s.rowId} -> offset=${byteOff} B -> O_DIRECT 对齐页=${aligned4k} B (页内偏移 ${inPage} B, 单次读 ${readLen} B)`
        );
      }
      lines.push(`   => 单 token 总计查表 ${(3 * nHeads)} 行 × 256 维 = ${3 * nHeads * 256} 个 BF16 特征送入 engram.wkv`);
      out.textContent = lines.join('\n');
    }

    runBtn.addEventListener('click', compute);
    headsSel.addEventListener('change', compute);
    compute();
  }

  function initContainerWidget() {
    const tabs = document.getElementById('containerTabs');
    const bar = document.getElementById('containerByteBar');
    const detail = document.getElementById('containerDetail');
    if (!tabs || !bar || !detail) return;

    const specs = {
      spkw: [
        {
          label: 'SpkwHeader',
          sub: '0..64 B',
          flex: 1.2,
          cls: 'seg-amber',
          info: `SpkwHeader (64 字节, #pragma pack(1))\n• magic[8]        = "SPKW0001"\n• version         = 1\n• world_size/rank = 集群节点数与当前 rank (0..N-1)\n• parallel_mode   = SINGLE(0) | TP_EP_2X(1) | EP_3X(2)\n• n_tensors       = 张量总数（约 24,000+）\n• config_json_off = 64, config_json_len\n• table_offset    = 4096B 对齐后的目录表起点\n• data_offset     = 4096B 对齐后的张量数据起点`
        },
        {
          label: 'config_json',
          sub: '64..align4k',
          flex: 1.3,
          cls: 'seg-blue',
          info: `内嵌 ModelConfig JSON（自包含，无需外部 config.json）\n• 紧接在 64B Header 之后\n• 记录 hidden_size=5120, num_hidden_layers=40, n_routed_experts=384, CSA2 / mHC / Engram / DSpark 全部超参\n• 末尾填充至 4096B 页边界`
        },
        {
          label: 'SpkwTensorEntry[]',
          sub: 'n × 176 B',
          flex: 2.0,
          cls: 'seg-purple',
          info: `定长张量目录表（每条严格 176 字节，可 O(1) 随机定位）\n• name[80]       : 规范化张量名 (UTF-8)\n• dtype / ndims  : 8 种 TensorDType (含 MXFP8 / MXFP4 / EXL3_TRELLIS)\n• shape[4]       : 逻辑形状，如 [2304, 5120]\n• bpw_x100/flags : 位宽×100 (275=2.75bpw, 425=MXFP4) + RHT 标志\n• data / scale / aux 三组 (offset, bytes) —— 天然支持 EXL3 三元组`
        },
        {
          label: '4096B 对齐张量区 (data / scale / aux)',
          sub: '~98–101 GiB',
          flex: 4.0,
          cls: 'seg-green',
          info: `张量主体区（每段 data / scale / aux 独立 4096B 页对齐）\n• Python 端 StreamingSpkwWriter 边写边每 256 MiB 驱逐页缓存，峰值 RAM < 2 GiB\n• C++ 端 WeightStore::load_spkw() 一次性申请单块连续 GPU Slab，流式 pread 装入，避免 24,000 次 cudaMalloc 碎片和双份内存占用`
        }
      ],
      spko: [
        {
          label: 'SpkoHeader',
          sub: '0..64 B',
          flex: 1.3,
          cls: 'seg-amber',
          info: `SpkoHeader (64 字节)\n• magic[8] = "SPKO0001", version = 1\n• n_tensors = 被覆盖的 wo_b / shared_experts.w2 张量数\n• meta_json_offset / len\n• table_offset / data_offset (均 4096B 对齐)`
        },
        {
          label: 'meta_json (含 KL)',
          sub: '64..align4k',
          flex: 1.8,
          cls: 'seg-blue',
          info: `去审查审计元数据（启动期强制校验！）\n• alpha, layers, include_shared_w2, preserve_row_norm\n• kl_divergence: WeightStore::apply_overlay() 会解析此字段，若 > 0.02 直接抛异常拒绝加载！`
        },
        {
          label: 'TensorEntry[]',
          sub: 'n × 176 B',
          flex: 1.8,
          cls: 'seg-purple',
          info: `复用 176 字节 SpkwTensorEntry 结构\n• 启动期走 is_allowed_spko_tensor() 白名单拦截：\n  仅允许 layers.{L}.attn.wo_b.weight 与 layers.{L}.ffn.shared_experts.w2.weight\n• 任何试图修改 mtp.* 或 routed experts 的文件会被立即拒绝`
        },
        {
          label: 'MXFP8 wo_b 数据 + scale',
          sub: '~0.5–1.5 GiB',
          flex: 3.4,
          cls: 'seg-green',
          info: `保范正交化后重编码的 MXFP8 权重 (E4M3FN + UE8M0 [32,32])\n• 2× Spark TP 模式下按 rank 自动列切片，3× Spark 直接整张覆盖\n• 拷入 GPU 后立即 munmap + POSIX_FADV_DONTNEED 释放，推理零额外开销`
        }
      ],
      spke: [
        {
          label: 'SpkeHeader + 补齐',
          sub: '0..4096 B',
          flex: 1.6,
          cls: 'seg-amber',
          info: `SpkeHeader (64 字节，末尾零填充到 4096 字节)\n• magic[8]       = "SPKE0001", version = 1\n• layer_id       = 1 或 14\n• num_embeddings = ~384,006,168 (L1) / ~384,016,682 (L14)\n• head_dim       = 256, block_size = 32\n• row_stride     = 264 字节\n• data_offset    = 4096`
        },
        {
          label: 'Row 0 (256B FP8 + 8B UE8M0)',
          sub: '264 B',
          flex: 2.1,
          cls: 'seg-green',
          info: `单行交错布局（264 字节/行）\n• [0..255]   : 256 个 FP8 E4M3FN 权重字节\n• [256..263] : 8 个 UE8M0 块缩放因子（每 32 维共用 1 字节）\n• 为什么交错存放？离线拆表把 weight 和 scale 粘在同一行里，在线随机查表只需 1 次 4KB O_DIRECT NVMe 读就能拿全，IO 次数直接减半！`
        },
        {
          label: 'Row 1 .. Row 384,006,167',
          sub: '~94.6 GiB / 表',
          flex: 4.5,
          cls: 'seg-blue',
          info: `3.84 亿行连续定长数组（严格驻留 NVMe，绝不常驻主存）\n• 行偏移公式：offset = 4096 + row_id * 264\n• 48/128 两级常驻线程池并发 O_DIRECT pread + 固定容量 Clock LRU 内存缓存`
        }
      ],
      spkm: [
        {
          label: 'MetaHdr',
          sub: '0..24 B',
          flex: 1.5,
          cls: 'seg-amber',
          info: `MetaHdr (24 字节，定义于 engram.cpp:L644)\n• magic[8]    = "SPKM0001"\n• vocab_size  = 原始词表大小\n• n_layers    = Engram 层数 (2)\n• max_ngram   = 4 (计算 2/3/4-gram)\n• comp_vocab  = 99,092 (归一化折叠后桶数)`
        },
        {
          label: 'compressed_token_map',
          sub: 'vocab × 4 B (int32)',
          flex: 3.5,
          cls: 'seg-blue',
          info: `原始 token_id → 折叠桶 ID 查表数组\n• 由 export_engram_meta.py 通过 NFKC + NFD + 去重音 + 小写 + 空白合并生成\n• 引擎 attach_engram_tables() 启动时自动在 .spke 同目录查找 engram_meta.bin，缺失会拒绝生产加载（防止哈希错位）`
        },
        {
          label: 'multipliers',
          sub: 'n_layers × 4 × 8 B (int64)',
          flex: 2.2,
          cls: 'seg-purple',
          info: `每层 4 个精确奇数哈希乘子\n• 由 numpy PCG64(seed = 10007 * layer_id) 生成并固化写入\n• 保证 C++ 与官方 Python inference/engram.py 哈希 ID 100% 逐位一致`
        }
      ]
    };

    function render(type) {
      const segs = specs[type];
      bar.innerHTML = `<div class="byte-bar">${segs
        .map(
          (s, i) =>
            `<div class="byte-seg ${s.cls}" style="flex:${s.flex}" data-idx="${i}"><strong>${s.label}</strong><span>${s.sub}</span></div>`
        )
        .join('')}</div>`;
      detail.textContent = segs[0].info;
      bar.querySelectorAll('.byte-seg').forEach((el) => {
        el.addEventListener('click', () => {
          detail.textContent = segs[Number(el.dataset.idx)].info;
        });
      });
    }

    tabs.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        tabs.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        render(btn.dataset.ctype);
      });
    });
    render('spkw');
  }

  function initEaqWidget() {
    const modeSel = document.getElementById('eaqMode');
    const slider = document.getElementById('eaqBpwSlider');
    const bpwVal = document.getElementById('eaqBpwVal');
    const bpwLabel = document.getElementById('eaqBpwLabel');
    const out = document.getElementById('eaqWidgetOut');
    if (!modeSel || !slider || !out) return;

    const nLayers = 40, hidden = 5120, inter = 2304, nExperts = 384;
    const paramsPerExpert = 3 * hidden * inter;
    const mtpGib = (3 * 128 * paramsPerExpert * 0.53125) / 1024 ** 3;
    const denseGib = 10.46;
    const engramNvmeGib = ((384006168 + 384016682) * 264) / 1024 ** 3;
    const scaleOverhead = 16 / 256; // 0.0625 bpw

    const candidates = [
      { mid: 2.75, edge: 3.0, hot: 3.0, hf: 0.25, desc: '最高智力档（25% 热点专家 3.0 bpw）' },
      { mid: 2.75, edge: 3.0, hot: 3.0, hf: 0.0, desc: '均衡高精度档（边界/桥接层 3.0 bpw）' },
      { mid: 2.5, edge: 3.0, hot: 3.0, hf: 0.25, desc: '2× Spark 黄金平衡档（留足 ~22 GiB KV 空间）' },
      { mid: 2.5, edge: 2.75, hot: 3.0, hf: 0.15, desc: '保守内存安全档' },
      { mid: 2.25, edge: 2.75, hot: 2.75, hf: 0.15, desc: '极限压缩兜底档' }
    ];

    function calc() {
      const mode = modeSel.value;
      const target = parseFloat(slider.value);
      bpwVal.textContent = target.toFixed(2);
      slider.disabled = mode !== 'exl3-2x';
      bpwLabel.style.opacity = mode === 'exl3-2x' ? '1' : '0.45';

      if (mode === 'native-3x') {
        const moeGib = (nLayers * nExperts * paramsPerExpert * 0.53125) / 1024 ** 3;
        const tot = moeGib + mtpGib + denseGib;
        const perRank = tot / 3 + 3.0;
        out.textContent = [
          `[PASS] mode=native-3x  world_size=3  有效位宽=4.250 bpw (官方无损 MXFP4 + UE8M0)`,
          `• 路由 MoE (40层×384专家) : ${moeGib.toFixed(2)} GiB`,
          `• DSpark MTP (3层×128专家): ${mtpGib.toFixed(2)} GiB (无损)`,
          `• Dense/Attn/Shared/Vision: ${denseGib.toFixed(2)} GiB (无损)`,
          `• 主干总计                : ${tot.toFixed(2)} GiB -> 单台 Spark ≈ ${perRank.toFixed(2)} GiB / 103.0 GiB 上限`,
          `• Engram NVMe (.spke L1+14): ${engramNvmeGib.toFixed(2)} GiB (零显存常驻)`
        ].join('\n');
        return;
      }

      let chosen = candidates[candidates.length - 1];
      let chosenStats = null;
      for (const c of candidates) {
        let totBits = 0;
        const totParams = nLayers * nExperts * paramsPerExpert;
        for (let l = 0; l < nLayers; l++) {
          const isEdge = l < 4 || l >= nLayers - 4 || l === 19 || l === 20;
          const baseB = isEdge ? c.edge : c.mid;
          const nHot = Math.round(nExperts * c.hf);
          const nCold = nExperts - nHot;
          totBits +=
            nHot * paramsPerExpert * (c.hot + scaleOverhead) +
            nCold * paramsPerExpert * (baseB + scaleOverhead);
        }
        const moeGib = totBits / 8 / 1024 ** 3;
        const avgB = totBits / totParams;
        const tot = moeGib + mtpGib + denseGib;
        const perRank = tot / 2 + 2.5;
        if (perRank <= 103.0 && avgB <= target + 0.12) {
          chosen = c;
          chosenStats = { moeGib, avgB, tot, perRank };
          break;
        }
        chosenStats = { moeGib, avgB, tot, perRank };
      }

      const status = chosenStats.perRank <= 103.0 ? 'PASS' : 'EXCEEDS_BUDGET';
      out.textContent = [
        `[${status}] mode=exl3-2x  world_size=2  选中档位: ${chosen.desc}`,
        `• 位宽分配: 边界层(L0-3, L19-20, L36-39)=${chosen.edge.toFixed(2)} bpw | 中间层=${chosen.mid.toFixed(2)} bpw | 热点专家(${Math.round(chosen.hf * 100)}%)=${chosen.hot.toFixed(2)} bpw`,
        `• 含 FP16 scale (+0.0625) 有效均摊位宽: ${chosenStats.avgB.toFixed(3)} bpw`,
        `• 路由 MoE: ${chosenStats.moeGib.toFixed(2)} GiB + MTP: ${mtpGib.toFixed(2)} GiB + Dense: ${denseGib.toFixed(2)} GiB = ${chosenStats.tot.toFixed(2)} GiB`,
        `• 单台 Spark 驻留权重 ≈ ${chosenStats.perRank.toFixed(2)} GiB / 103.0 GiB 红线（余量 ${(121.7 - chosenStats.perRank).toFixed(1)} GiB 给 KV Cache 与 Scratch）`,
        `• Engram NVMe (.spke): ${engramNvmeGib.toFixed(2)} GiB（独立放磁盘，不占 128 GB 统一内存）`
      ].join('\n');
    }

    modeSel.addEventListener('change', calc);
    slider.addEventListener('input', calc);
    calc();
  }

  function initAblitWidget() {
    const aSlider = document.getElementById('ablitAlphaSlider');
    const angSlider = document.getElementById('ablitAngleSlider');
    const aVal = document.getElementById('ablitAlphaVal');
    const angVal = document.getElementById('ablitAngleVal');
    const out = document.getElementById('ablitWidgetOut');
    if (!aSlider || !angSlider || !out) return;

    function calc() {
      const alpha = parseFloat(aSlider.value);
      const deg = parseFloat(angSlider.value);
      aVal.textContent = alpha.toFixed(2);
      angVal.textContent = `${deg}°`;
      const rad = (deg * Math.PI) / 180;
      // Unit refusal direction r = (1, 0), original column w = (cos θ, sin θ) with ||w|| = 1.0
      const wx = Math.cos(rad);
      const wy = Math.sin(rad);
      // Naive orthogonalization: w' = w - alpha * (r·w) * r
      const wpx = wx - alpha * wx;
      const wpy = wy;
      const naiveNorm = Math.hypot(wpx, wpy);
      const normDropPct = (1 - naiveNorm) * 100;
      // Norm-preserving: w'' = w' * (||w|| / ||w'||)
      const scale = naiveNorm > 1e-9 ? 1.0 / naiveNorm : 1.0;
      const wppx = wpx * scale;
      const wppy = wpy * scale;
      const finalNorm = Math.hypot(wppx, wppy);
      const drift = Math.abs(finalNorm - 1.0);

      out.textContent = [
        `假设拒绝方向 r̂ = (1, 0)，原 wo_b 某列向量 w = (${wx.toFixed(4)}, ${wy.toFixed(4)})，原始 L2 范数 ||w|| = 1.0000`,
        ``,
        `1) 朴素消融  w'  = w - α(r̂·w)r̂ = (${wpx.toFixed(4)}, ${wpy.toFixed(4)})`,
        `   • 残余拒绝投影 r̂·w' = ${wpx.toFixed(4)}（从 ${wx.toFixed(4)} 降至 ${((wpx / wx) * 100).toFixed(1)}%）`,
        `   • ⚠️ 列 L2 范数塌缩至 ${naiveNorm.toFixed(4)}（损失 ${normDropPct.toFixed(1)}% —— 会直接破坏 4-stream mHC 尺度平衡！）`,
        ``,
        `2) 保范正交  w'' = w' · (||w|| / ||w'||) = (${wppx.toFixed(4)}, ${wppy.toFixed(4)})`,
        `   • 残余拒绝投影 r̂·w'' = ${wppx.toFixed(4)}${alpha === 1 ? '  ← 依然严格正交为 0！' : ''}`,
        `   • ✅ 列 L2 范数 = ${finalNorm.toFixed(6)}（相对漂移 ${drift.toExponential(1)} << 硬约束 1e-4）`
      ].join('\n');
    }

    aSlider.addEventListener('input', calc);
    angSlider.addEventListener('input', calc);
    calc();
  }

  function initPrefillWidget() {
    const topoSel = document.getElementById('pfTopo');
    const promptSlider = document.getElementById('pfPromptLen');
    const matchedSlider = document.getElementById('pfMatched');
    const chunkSel = document.getElementById('pfMaxChunk');
    const promptVal = document.getElementById('pfPromptLenVal');
    const matchedVal = document.getElementById('pfMatchedVal');
    const out = document.getElementById('prefillWidgetOut');
    if (!topoSel || !promptSlider || !out) return;

    function calc() {
      const topo = topoSel.value;
      const promptLen = parseInt(promptSlider.value, 10);
      let matched = Math.min(parseInt(matchedSlider.value, 10), Math.max(0, promptLen - 4));
      matched = Math.floor(matched / 4) * 4;
      const maxChunk = parseInt(chunkSel.value, 10);

      promptVal.textContent = String(promptLen);
      matchedVal.textContent = String(matched);

      const chunks = [];
      let pos = matched;
      while (pos < promptLen) {
        let cur = maxChunk;
        while (cur > 256) {
          const estComp = pos + cur;
          if (cur * estComp * 4 <= 128 * 1024 * 1024) break;
          cur = Math.floor(cur / 2);
        }
        const end = Math.min(promptLen, pos + cur);
        const cLen = end - pos;
        const idxMib = (cLen * end * 4) / (1024 * 1024);
        let moePath = 'use_fused_moe (零同步融合 GEMV)';
        if (topo === 'mxfp4-3x' && cLen >= 96) {
          moePath = 'launch_moe_prefill_mxfp4_tc (PDL + MXFP4 TC)';
        } else if (topo === 'exl3-2x' && cLen >= 192) {
          moePath = 'launch_moe_prefill_exl3_fp8_tc (片上 EXL3→FP8 TC)';
        }
        const attnPath = cLen >= 16 ? 'csa2_sparse_attn_prefill_tc_kernel (BF16 TC)' : 'Split-K Decode Attn';
        const engramPool = cLen * 24 > 96 ? '128 线程满载 + 行号排序' : '48 线程快速池';
        chunks.push({ idx: chunks.length + 1, start: pos, end, cLen, idxMib, moePath, attnPath, engramPool });
        pos = end;
      }

      const lines = [
        `输入摘要: prompt=${promptLen} tok | Radix 命中=${matched} tok (${((matched / promptLen) * 100).toFixed(1)}% 跳过) | 待预填充后缀=${promptLen - matched} tok`,
        `分块总步数: ${chunks.length} 次 forward_internal()（上限 SPARK_PREFILL_CHUNK=${maxChunk}，受 Indexer ≤ 128 MiB 约束）`,
        ``
      ];
      const show = chunks.slice(0, 8);
      for (const c of show) {
        const rdmaBytesKb = (c.cLen * 5120 * 2) / 1024;
        const rdmaMode = rdmaBytesKb >= 64 ? '双轨 50/50 条带化 + 分片 AllReduce' : '低延迟单包直发';
        lines.push(
          `Chunk #${c.idx} [${c.start}..${c.end}) len=${c.cLen} | idx_sc=${c.idxMib.toFixed(1)} MiB`
        );
        lines.push(`   • MoE   : ${c.moePath}`);
        lines.push(`   • CSA2  : ${c.attnPath}  |  Engram: ${c.engramPool}`);
        lines.push(`   • RDMA  : ~${rdmaBytesKb.toFixed(0)} KiB (BF16) -> ${rdmaMode}`);
      }
      if (chunks.length > show.length) {
        lines.push(`... 其余 ${chunks.length - show.length} 块模式相同（尾部长度 ${chunks[chunks.length - 1].cLen}）`);
      }
      out.textContent = lines.join('\n');
    }

    topoSel.addEventListener('change', calc);
    promptSlider.addEventListener('input', calc);
    matchedSlider.addEventListener('input', calc);
    chunkSel.addEventListener('change', calc);
    calc();
  }

  function initDecodingWidget() {
    const topoSel = document.getElementById('decTopo');
    const concSlider = document.getElementById('decConc');
    const specSel = document.getElementById('decSpec');
    const accSlider = document.getElementById('decAcc');
    const concVal = document.getElementById('decConcVal');
    const accVal = document.getElementById('decAccVal');
    const out = document.getElementById('decodingWidgetOut');
    if (!topoSel || !concSlider || !out) return;

    function calc() {
      const topo = topoSel.value;
      const conc = parseInt(concSlider.value, 10);
      const spec = specSel.value;
      const accPct = parseInt(accSlider.value, 10);
      concVal.textContent = String(conc);
      accVal.textContent = `${accPct}%`;

      const isEp3 = topo === 'ep3';
      const draftCap = spec === 'off' ? 0 : (conc <= 1 ? 5 : conc === 2 ? 4 : conc <= 4 ? 3 : 2);
      const maxPerSlot = Math.min(draftCap, Math.max(0, Math.floor((42 - conc) / conc)));
      const totalM = conc * (1 + maxPerSlot);
      const perSlotM = 1 + maxPerSlot;

      const splitK = perSlotM <= 2 ? 16 : perSlotM <= 4 ? 8 : perSlotM <= 15 ? 4 : 1;
      const graphsPerLayer = conc === 1 ? (isEp3 ? '2 次 (Graph A + 折叠 wo_a/wo_b 的 Graph B)' : '3 次 (Graph A + Graph A2 TP Attn + Graph B)') : '批处理共享 Linear/MoE + SlotSwapGuard 逐槽 CSA2';
      const moeKernel = isEp3
        ? 'launch_moe_decode_w13_swiglu_mxfp4 + w2_reduce (融合 shared_stream_)'
        : 'launch_moe_decode_exl3_paired (确定性双专家 + 融合 shared_stream_)';

      const acc = accPct / 100;
      const expAccepted = spec === 'off' ? 0 : maxPerSlot * acc;
      const tokensPerVerify = 1 + expAccepted;
      let ctrlHint = '保持当前 eff_conf_thresh 稳定';
      if (spec === 'dspark') {
        if (acc > 0.75) ctrlHint = 'EMA > 75% -> 主动放松阈值 (-0.05)，多猜更长草稿';
        else if (acc < 0.35) ctrlHint = 'EMA < 35% -> 主动收紧阈值 (+0.07)，减少无效验证';
      } else if (spec === 'copy') {
        ctrlHint = '后缀 6-12 token 精确匹配命中 -> 直接跳过 ~6.7 ms DSpark MTP 推理！';
      } else {
        ctrlHint = '纯自回归单步模式（不启用投机）';
      }

      const lines = [
        `执行形态: ${conc === 1 ? '单请求极速路径 (model_generate.cpp)' : `连续批处理 Continuous Batching (${conc} 活跃槽位, model_batch.cpp)`}`,
        `• 每槽草稿上限 k = ${maxPerSlot} -> 主模型单次前向总 token 数 M = ${totalM}（满足 M×topk=${totalM * 6} ≤ 252 确定性红线）`,
        `• CUDA Graph 形态 : ${graphsPerLayer}`,
        `• MoE 解码算子    : ${moeKernel}`,
        `• CSA2 注意力并行 : 单槽查询长=${perSlotM} -> Split-K = ${splitK}（防低 M 时 SM 饥饿）`,
        `• RDMA 通信       : 默认 BF16-wire AllReduce（${isEp3 ? 'Attention 零通信，仅 MoE 1-RTT 三角直连' : 'Attn + MoE 双轨直连'}）`,
        `• 投机收益估算    : 单次验证产出 ≈ ${tokensPerVerify.toFixed(2)} tok/槽（系统总产出 ≈ ${(tokensPerVerify * conc).toFixed(2)} tok/step）`,
        `• 自适应控制器    : ${ctrlHint}`
      ];
      out.textContent = lines.join('\n');
    }

    topoSel.addEventListener('change', calc);
    concSlider.addEventListener('input', calc);
    specSel.addEventListener('change', calc);
    accSlider.addEventListener('input', calc);
    calc();
  }

  function initCsa2Widget() {
    const ctxSlider = document.getElementById('csa2Ctx');
    const topkSel = document.getElementById('csa2Topk');
    const slotsSlider = document.getElementById('csa2Slots');
    const ctxVal = document.getElementById('csa2CtxVal');
    const slotsVal = document.getElementById('csa2SlotsVal');
    const out = document.getElementById('csa2WidgetOut');
    if (!ctxSlider || !out) return;

    function calc() {
      const ctx = parseInt(ctxSlider.value, 10);
      const topk = parseInt(topkSel.value, 10);
      const slots = parseInt(slotsSlider.value, 10);
      ctxVal.textContent = String(ctx);
      slotsVal.textContent = String(slots);

      // Standard BF16 MHA reference (40 layers, 64 heads, 128 dim, K+V in BF16)
      const stdKvPerSlotBytes = 40 * ctx * 64 * 128 * 2 * 2;
      // DeepSeek-V4.1 CSA2:
      // 1) 40 layers sliding window (128+32 rows * 512 * 2B BF16)
      const swBytes = 40 * 160 * 512 * 2;
      // 2) Only 4 kv_source layers store compressed groups (ctx/2 groups * (288B FP4+scale + 256B index_k))
      const compGroups = Math.ceil(ctx / 2);
      const compBytes = 4 * compGroups * (288 + 256);
      // 3) 3 MTP layers sliding window (128 * 512 * 2B)
      const mtpSwBytes = 3 * 128 * 512 * 2;
      const csa2PerSlotBytes = swBytes + compBytes + mtpSwBytes;

      const ratio = stdKvPerSlotBytes / csa2PerSlotBytes;
      const effectiveTokens = Math.min(ctx, 128 + topk * 2);
      const sparseRatio = (1 - effectiveTokens / ctx) * 100;

      out.textContent = [
        `上下文 = ${ctx} tok | 并发槽位 = ${slots} | 压缩组数 (ratio=2) = ${compGroups} 组`,
        ``,
        `1) KV Cache 显存对比（单槽位 → ${slots} 槽位合计）:`,
        `   • 传统 40 层 MHA BF16 KV : ${(stdKvPerSlotBytes / 1024 ** 3).toFixed(2)} GiB  →  ${((stdKvPerSlotBytes * slots) / 1024 ** 3).toFixed(2)} GiB`,
        `   • DeepSeek-V4.1 CSA2 KV  : ${(csa2PerSlotBytes / 1024 ** 2).toFixed(1)} MiB  →  ${((csa2PerSlotBytes * slots) / 1024 ** 2).toFixed(1)} MiB` +
          `  （压缩比高达 ${ratio.toFixed(1)}×！）`,
        `     ├─ 40 层滑窗 SW=128 (+32 pad) : ${(swBytes / 1024 ** 2).toFixed(1)} MiB`,
        `     ├─ 4 层 kv_source 压缩+索引   : ${(compBytes / 1024 ** 2).toFixed(1)} MiB (FP4 288B + IndexK 256B / 组)`,
        `     └─ 3 层 DSpark MTP 滑窗 KV    : ${(mtpSwBytes / 1024 ** 2).toFixed(2)} MiB`,
        ``,
        `2) 注意力计算稀疏度:`,
        `   • 每查询仅 attend 128 精确滑窗 + ${Math.min(compGroups, topk)} 远端压缩组 ≈ 覆盖 ${effectiveTokens} 等效位置`,
        `   • 跳过远端冗余计算比例: ${Math.max(0, sparseRatio).toFixed(1)}%`
      ].join('\n');
    }

    ctxSlider.addEventListener('input', calc);
    topkSel.addEventListener('change', calc);
    slotsSlider.addEventListener('input', calc);
    calc();
  }

  function initRdmaWidget() {
    const topoSel = document.getElementById('rdmaTopo');
    const mSlider = document.getElementById('rdmaM');
    const wireSel = document.getElementById('rdmaWire');
    const mVal = document.getElementById('rdmaMVal');
    const out = document.getElementById('rdmaWidgetOut');
    if (!topoSel || !mSlider || !out) return;

    function calc() {
      const topo = topoSel.value;
      const m = parseInt(mSlider.value, 10);
      const elemBytes = wireSel.value === 'bf16' ? 2 : 4;
      mVal.textContent = String(m);

      const perAllReduceBytes = m * 5120 * elemBytes;
      const perLayerCount = topo === '3x' ? 1 : 2;
      const totalStepAllReduces = 40 * perLayerCount;
      const totalStepBytes = totalStepAllReduces * perAllReduceBytes;
      const chunkRows = elemBytes === 2 ? 160 : 64;
      const chunksPerAr = Math.ceil(m / chunkRows);
      const dualRailActive = perAllReduceBytes >= 32 * 1024;
      const wireSpeedGbps = topo === '2x' ? (dualRailActive ? 400 : 200) : 200;
      const estWireUs = (perAllReduceBytes * 8) / (wireSpeedGbps * 1e3); // microseconds

      out.textContent = [
        `集群拓扑: ${topo === '3x' ? '3× Spark (EP_3X / Native-TP3，无交换机三角直连)' : '2× Spark (TP_EP_2X，双轨直连)'}`,
        `• 单次 AllReduce 载荷 : ${m} × 5120 × ${elemBytes}B = ${(perAllReduceBytes / 1024).toFixed(1)} KiB（分片数=${chunksPerAr}，永不超 8 MiB Staging MR）`,
        `• 40 层总 AllReduce 次: ${totalStepAllReduces} 次/步（每层 ${perLayerCount} 次：${topo === '3x' ? '仅 FFN，Attention 零通信！' : 'Attn + FFN 各 1 次'}）`,
        `• 单步累计通信量      : ${(totalStepBytes / (1024 * 1024)).toFixed(2)} MiB`,
        `• 底层传输模式        : ${
          topo === '3x'
            ? '1-RTT 全互联并行互发 + GPU 融合 add3（省去 Ring 多跳！）'
            : dualRailActive
              ? '双口 ConnectX-7 50/50 并行条带化 (400GbE 峰值)'
              : '低延迟单轨直发 (小包优先避开拆分同步开销)'
        }`,
        `• 理论纯线速传输耗时  : ~${estWireUs.toFixed(2)} µs / 次（不含 ~4–8 µs RoCE 门铃 RTT）`
      ].join('\n');
    }

    topoSel.addEventListener('change', calc);
    mSlider.addEventListener('input', calc);
    wireSel.addEventListener('change', calc);
    calc();
  }

  function initDsparkWidget() {
    const probsIn = document.getElementById('dsProbs');
    const threshSlider = document.getElementById('dsThresh');
    const threshVal = document.getElementById('dsThreshVal');
    const runBtn = document.getElementById('dsRunBtn');
    const out = document.getElementById('dsparkWidgetOut');
    if (!probsIn || !out) return;

    function calc() {
      const thresh = parseFloat(threshSlider.value);
      threshVal.textContent = thresh.toFixed(2);
      const probs = probsIn.value
        .split(/[,\s]+/)
        .map((s) => parseFloat(s))
        .filter((x) => Number.isFinite(x) && x >= 0 && x <= 1);
      if (probs.length === 0) {
        out.textContent = '请输入 0~1 之间的置信度序列，例如: 0.92, 0.85, 0.72, 0.58, 0.40';
        return;
      }

      // Fixed threshold
      let fixedAccept = 0;
      let fixedExp = 1.0;
      let fixedPcum = 1.0;
      for (const p of probs) {
        if (p < thresh) break;
        fixedPcum *= p;
        fixedExp += fixedPcum;
        fixedAccept++;
      }
      const fixedMs = 36.0 + fixedAccept * 7.5;
      const fixedTps = (fixedExp * 1000) / fixedMs;

      // Optimal stopping (model_dspark.cpp:L313-L379)
      let pCum = 1.0, expToks = 1.0, stepMs = 36.0;
      const dtMoe = 7.5;
      let optAccept = 0;
      const trace = [];
      for (let i = 0; i < probs.length; i++) {
        const p = probs[i];
        pCum *= p;
        const hurdle = (dtMoe * expToks) / stepMs;
        const ok = pCum >= hurdle;
        trace.push(
          `   step ${i}: p=${p.toFixed(2)} -> p_cum=${pCum.toFixed(3)} vs 边际门槛=${hurdle.toFixed(3)}  =>  ${ok ? '✅ 采纳' : '🛑 停步'}`
        );
        if (!ok) break;
        expToks += pCum;
        stepMs += dtMoe;
        optAccept++;
      }
      const optTps = (expToks * 1000) / stepMs;

      out.textContent = [
        `1) 固定阈值法 (conf_threshold = ${thresh.toFixed(2)}):`,
        `   • 采纳草稿数 = ${fixedAccept} | 期望产出 = ${fixedExp.toFixed(2)} tok | 估算耗时 = ${fixedMs.toFixed(1)} ms | 期望吞吐 = ${fixedTps.toFixed(1)} tok/s`,
        ``,
        `2) 最优停步法 (SPARK_OPTIMAL_STOP=1, 基础步=36.0ms, Δt_moe=7.5ms):`,
        ...trace,
        `   • 采纳草稿数 = ${optAccept} | 期望产出 = ${expToks.toFixed(2)} tok | 估算耗时 = ${stepMs.toFixed(1)} ms | 期望吞吐 = ${optTps.toFixed(1)} tok/s`
      ].join('\n');
    }

    runBtn.addEventListener('click', calc);
    threshSlider.addEventListener('input', calc);
    calc();
  }

  function initFpWidget() {
    const fmtSel = document.getElementById('fpFormat');
    const rawSlider = document.getElementById('fpRaw');
    const scaleSlider = document.getElementById('fpScale');
    const rawVal = document.getElementById('fpRawVal');
    const scaleVal = document.getElementById('fpScaleVal');
    const out = document.getElementById('fpWidgetOut');
    if (!fmtSel || !rawSlider || !out) return;

    const fp4Lut = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6];

    function calc() {
      const fmt = fmtSel.value;
      if (fmt === 'e2m1') {
        rawSlider.max = '15';
        if (parseInt(rawSlider.value, 10) > 15) rawSlider.value = '6';
      } else {
        rawSlider.max = '255';
      }
      const raw = parseInt(rawSlider.value, 10);
      const u = parseInt(scaleSlider.value, 10);
      const expScale = u - 127;
      const scaleF32 = u === 255 ? 0 : Math.pow(2, expScale);

      rawVal.textContent = `0x${raw.toString(16).toUpperCase().padStart(2, '0')} (${raw})`;
      scaleVal.textContent = `${u} (2^${expScale} = ${scaleF32.toPrecision(4)})`;

      if (fmt === 'e4m3') {
        const sign = (raw >> 7) & 1;
        const exp = (raw >> 3) & 0xf;
        const man = raw & 0x7;
        const bits = raw.toString(2).padStart(8, '0');
        let base = 0;
        let kind = '正规数 (Normal)';
        if (exp === 0) {
          base = man * Math.pow(2, -9);
          kind = '次正规数 (Subnormal: man × 2^-9)';
        } else if (exp === 15 && man === 7) {
          base = 0;
          kind = 'NaN 编码（spark-lang 引擎安全映射为 0.0）';
        } else {
          base = (1 + man / 8) * Math.pow(2, exp - 7);
        }
        const signedBase = sign ? -base : base;
        const finalVal = signedBase * scaleF32;
        out.textContent = [
          `FP8 E4M3FN 二进制分解: [${bits[0]}] [${bits.slice(1, 5)}] [${bits.slice(5)}]  ->  sign=${sign}, exp=${exp} (unbiased ${exp - 7}), man=${man}`,
          `• 类型            : ${kind}`,
          `• 未缩放值        : ${signedBase.toPrecision(6)}`,
          `• UE8M0 块缩放    : (uint32(${u}) << 23) = 2^(${expScale}) = ${scaleF32.toPrecision(6)}`,
          `• 最终还原 FP32 值: ${finalVal.toPrecision(6)}`
        ].join('\n');
      } else {
        const sign = (raw >> 3) & 1;
        const exp = (raw >> 1) & 0x3;
        const man = raw & 0x1;
        const bits = raw.toString(2).padStart(4, '0');
        const base = fp4Lut[raw];
        const finalVal = base * scaleF32;
        out.textContent = [
          `FP4 E2M1 二进制分解: [${bits[0]}] [${bits.slice(1, 3)}] [${bits[3]}]  ->  sign=${sign}, exp=${exp}, man=${man}`,
          `• FP4_LUT[${raw}] 查表值 : ${base.toFixed(1)}（每字节打包 2 个权重：低 4 位 + 高 4 位）`,
          `• UE8M0 块缩放    : 2^(${expScale}) = ${scaleF32.toPrecision(6)}（每 32 权重共用 1 字节，综合 4.25 bpw）`,
          `• 最终还原 FP32 值: ${finalVal.toPrecision(6)}`
        ].join('\n');
      }
    }

    fmtSel.addEventListener('change', calc);
    rawSlider.addEventListener('input', calc);
    scaleSlider.addEventListener('input', calc);
    calc();
  }

  function initMemWidget() {
    const topoSel = document.getElementById('memTopo');
    const radixSlider = document.getElementById('memRadix');
    const engramSlider = document.getElementById('memEngram');
    const batchSlider = document.getElementById('memBatch');
    const visionSel = document.getElementById('memVision');
    const radixVal = document.getElementById('memRadixVal');
    const engramVal = document.getElementById('memEngramVal');
    const batchVal = document.getElementById('memBatchVal');
    const out = document.getElementById('memWidgetOut');
    if (!topoSel || !out) return;

    function calc() {
      const weightsGib = parseFloat(topoSel.value);
      const visionGib = parseFloat(visionSel.value);
      const radixMib = parseInt(radixSlider.value, 10);
      const engramMib = parseInt(engramSlider.value, 10);
      const maxBatch = parseInt(batchSlider.value, 10);

      radixVal.textContent = String(radixMib);
      engramVal.textContent = String(engramMib);
      batchVal.textContent = String(maxBatch);

      const totalWeights = weightsGib + visionGib;
      const radixGib = radixMib / 1024;
      const engramGib = (engramMib * 2) / 1024; // 2 tables (L1 & L14)
      const kvAndSlotsGib = maxBatch * 0.45; // CSA2 compressed KV + MTP window per slot (~32K ctx)
      const scratchAndGraphGib = 2.8; // Scratch arena + CUDA Graph + RDMA MRs + runtime
      const peakRss = totalWeights + radixGib + engramGib + kvAndSlotsGib + scratchAndGraphGib;
      const sysTotal = 121.69;
      const headroom = sysTotal - peakRss;

      const wOk = totalWeights <= 104.0;
      const rOk = peakRss <= 112.0;
      const verdict = wOk && rOk
        ? `✅ PASS（严格满足红线：权重 ≤ 104 GiB 且总峰值 ≤ 112 GiB，余量 ${headroom.toFixed(2)} GiB）`
        : `⚠️ 触及红线！建议调低 SPARK_RADIX_CACHE_MB、SPARK_ENGRAM_CACHE_MB 或 SPARK_MAX_BATCH`;

      out.textContent = [
        `健康结论: ${verdict}`,
        ``,
        `• 主权重 Single-Slab (.spkw) : ${weightsGib.toFixed(2)} GiB${visionGib > 0 ? ` + vision.spkw ${visionGib.toFixed(2)} GiB = ${totalWeights.toFixed(2)} GiB` : ''}`,
        `• RadixPrefixCache 上限      : ${radixGib.toFixed(2)} GiB  (SPARK_RADIX_CACHE_MB=${radixMib})`,
        `• Engram Clock LRU (L1+L14)  : ${engramGib.toFixed(2)} GiB  (2 × ${engramMib} MiB；189 GiB 本体严格常驻 NVMe)`,
        `• ${maxBatch} 槽位 CSA2+MTP KV Cache   : ~${kvAndSlotsGib.toFixed(2)} GiB`,
        `• Scratch Arena + Graph + MR : ~${scratchAndGraphGib.toFixed(2)} GiB`,
        `──────────────────────────────────────────────────────`,
        `估算进程峰值 RSS             : ${peakRss.toFixed(2)} / ${sysTotal.toFixed(2)} GiB 可用统一内存（Linux 安全余量 ${headroom.toFixed(2)} GiB）`
      ].join('\n');
    }

    topoSel.addEventListener('change', calc);
    radixSlider.addEventListener('input', calc);
    engramSlider.addEventListener('input', calc);
    batchSlider.addEventListener('input', calc);
    visionSel.addEventListener('change', calc);
    calc();
  }

  function initDsmlWidget() {
    const presetSel = document.getElementById('dsmlPreset');
    const runBtn = document.getElementById('dsmlRunBtn');
    const out = document.getElementById('dsmlWidgetOut');
    if (!presetSel || !out) return;

    const samples = {
      tool:
        '<think>用户询问东京天气，我需要调用 get_weather 工具。</think>' +
        '好的，我这就帮你查询东京的实时天气。\n' +
        '<｜DSML｜ calls><｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="city" string="true">Tokyo</｜DSML｜ parameter><｜DSML｜ parameter name="unit" string="true">celsius</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>',
      chat:
        '<think>这道题只需直接计算 2^10 = 1024，无需工具调用。</think>' +
        '2 的 10 次方等于 1024。',
      multi:
        '<think>需要同时对比北京和上海的天气，发起两次并行调用。</think>' +
        '<｜DSML｜ calls>' +
        '<｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="city" string="true">Beijing</｜DSML｜ parameter></｜DSML｜ invoke>' +
        '<｜DSML｜ invoke name="get_weather"><｜DSML｜ parameter name="city" string="true">Shanghai</｜DSML｜ parameter></｜DSML｜ invoke>' +
        '</｜DSML｜ calls>'
    };

    function parseSample() {
      const raw = samples[presetSel.value] || samples.tool;
      let reasoning = '';
      let rest = raw;
      const thinkMatch = raw.match(/<think>([\s\S]*?)<\/think>/);
      if (thinkMatch) {
        reasoning = thinkMatch[1].trim();
        rest = raw.slice(thinkMatch.index + thinkMatch[0].length);
      }
      const dsmlStart = rest.indexOf('<｜DSML｜ calls>');
      const content = (dsmlStart >= 0 ? rest.slice(0, dsmlStart) : rest).trim();
      const calls = [];
      if (dsmlStart >= 0) {
        const invokeRe = /<｜DSML｜ invoke name="([^"]+)">([\s\S]*?)<\/｜DSML｜ invoke>/g;
        let m;
        let idx = 1;
        while ((m = invokeRe.exec(rest)) !== null) {
          const args = {};
          const paramRe = /<｜DSML｜ parameter name="([^"]+)"(?:\s+string="(true|false)")?>([\s\S]*?)<\/｜DSML｜ parameter>/g;
          let pm;
          while ((pm = paramRe.exec(m[2])) !== null) {
            args[pm[1]] = pm[2] === 'false' ? JSON.parse(pm[3]) : pm[3];
          }
          calls.push({
            id: `call_spark_${idx++}`,
            type: 'function',
            function: { name: m[1], arguments: JSON.stringify(args) }
          });
        }
      }

      out.textContent = [
        `[模型原始输出]`,
        raw,
        ``,
        `[ToolStreamParser SSE 分流结果（客户端绝不会看到原始 <think> 或 DSML 标签！）]`,
        `1) delta.reasoning_content : ${JSON.stringify(reasoning)}`,
        `2) delta.content           : ${JSON.stringify(content)}`,
        `3) delta.tool_calls        : ${calls.length ? JSON.stringify(calls, null, 2) : '[] (无工具调用)'}`
      ].join('\n');
    }

    runBtn.addEventListener('click', parseSample);
    presetSel.addEventListener('change', parseSample);
    parseSample();
  }

  function initGlossaryWidget() {
    const search = document.getElementById('glossarySearch');
    const cats = document.getElementById('glossaryCats');
    const tbody = document.getElementById('glossaryTbody');
    const countPill = document.getElementById('glossaryCountPill');
    if (!tbody) return;

    const terms = [
      { t: 'Engram', c: 'model', cn: '条件记忆', d: 'DeepSeek-AI & 北大（2026）提出的 O(1) 多头 N-gram 查表记忆模块；在 1214 的 L1/L14 共占 189.12 GiB，本引擎严格放 NVMe 异步预取。', go: 'engram' },
      { t: 'CED', c: 'model', cn: '模型架构', d: 'Compressor-Encoder-Decoder 40 层主干架构，L0–L19 为 Encoder，L19–L20 为桥接层，L20–L39 为 Decoder。', go: 'csa2-mhc' },
      { t: 'mHC', c: 'model', cn: '模型架构', d: 'Manifold-Constrained Hyper-Connections，维护 hc_mult=4 条并行残差流并用 20 步 Sinkhorn 双随机矩阵混合。', go: 'csa2-mhc' },
      { t: 'Sinkhorn-Knopp', c: 'model', cn: '模型架构', d: '迭代行列归一化算法，将 4×4 混合矩阵投影到 Birkhoff 双随机多面体，防止 40 层深度传播幅度爆炸。', go: 'csa2-mhc' },
      { t: 'CSA2', c: 'model', cn: '模型架构', d: 'Compressed Sparse Attention v2：滑动窗口 128 + ratio=2 Softmax 压缩器 + 两级 Indexer Top-K + 仅 4/40 层 kv_source 共享 FP4 KV。', go: 'csa2-mhc' },
      { t: 'kv_source', c: 'model', cn: '模型架构', d: '40 层里只有 4 层负责生成并保存远端压缩 KV 与 Index K，其后多层直接共享复用，把 KV 显存压到极低。', go: 'csa2-mhc' },
      { t: 'attn_sink', c: 'model', cn: '模型架构', d: '每头可学习的注意力汇聚项（Attention Sink），参与 CSA2 联合 Softmax 分母归约，稳定长上下文注意力分布。', go: 'csa2-mhc' },
      { t: 'DSpark / MTP', c: 'model', cn: '模型架构', d: '3 层 Multi-Token Prediction 投机草稿网络（13.59B，128 专家），用 [last_tok, NOISE...] 一次并行猜多步并附带 Markov & Confidence Head。', go: 'dspark' },
      { t: 'p_cum Optimal Stop', c: 'model', cn: '模型架构', d: '边际期望吞吐最优停步：当累积置信度 p_cum < Δt_moe * exp_toks / step_ms 时立刻停草稿，最大化 tok/s。', go: 'dspark' },
      { t: 'COPY_FIRST', c: 'model', cn: '模型架构', d: '无损后缀复制草稿器（Copy-Drafter）：在最近 4096 token 中精确匹配 6–12 token 后缀，命中直接省去 ~6.7 ms MTP 推理。', go: 'decoding' },
      { t: '.spkw / .spko / .spke', c: 'quant', cn: '量化与格式', d: 'spark-lang 自研 4096B 页对齐二进制容器：.spkw 存单机主权重，.spko 存去审查补丁，.spke 存 264B/行 Engram NVMe 表。', go: 'containers' },
      { t: 'SPKM0001', c: 'quant', cn: '量化与格式', d: 'engram_meta.bin 魔数，固化 99,092 桶词表折叠映射与 PCG64(10007*layer_id) 奇数哈希乘子。', go: 'containers' },
      { t: 'EXL3 / QTIP Trellis', c: 'quant', cn: '量化与格式', d: '基于 16-bit 移位寄存器状态链 + Knuth 哈希高斯码本 + Viterbi 编码的超低比特矢量量化，在 2.75–2.85 bpw 下逼近无损。', go: 'quantizer' },
      { t: 'RHT', c: 'quant', cn: '量化与格式', d: 'Randomized Hadamard Transform（16 点随机符号 Walsh-Hadamard 旋转），量化前消除离群值使权重分布高斯化，推理时片上反变换。', go: 'quantizer' },
      { t: 'EAQ', c: 'quant', cn: '量化与格式', d: 'Expert-Aware Quantization：按边界层（L0-3/L19-20/L36-39）与热点专家敏感度动态分配 2.5–3.0 bpw，并硬卡 103 GiB 预算。', go: 'quantizer' },
      { t: 'LDLQ', c: 'quant', cn: '量化与格式', d: '基于校准集 Hessian H=XᵀX+λI 的块 LDL 二阶误差反馈，把已量化列的误差补偿到未量化列。', go: 'quantizer' },
      { t: 'MXFP4 (E2M1 + UE8M0)', c: 'quant', cn: '量化与格式', d: '官方路由 MoE 原生格式：4-bit 浮点（每字节 2 权重）+ 每 32 元素 1 字节 UE8M0 块指数，综合 4.25 bpw，3× Spark 零损直跑。', go: 'cuda-gb10' },
      { t: 'MXFP8 (E4M3FN + UE8M0)', c: 'quant', cn: '量化与格式', d: '8-bit 浮点（max=448）+ 32×32 块 UE8M0 缩放，广泛用于 Attention / wo_b / Shared Experts 与 Blackwell 硬件 MMA。', go: 'cuda-gb10' },
      { t: 'UE8M0', c: 'quant', cn: '量化与格式', d: '纯 8 位无符号 IEEE 指数（bias=127），左移 23 位即可变成 FP32 的 2 次幂缩放因子，无尾数开销。', go: 'cuda-gb10' },
      { t: 'Abliteration', c: 'ablit', cn: '去审查', d: '免微调的机械可解释性去审查技术：定位模型残差流中的拒绝子空间并从输出权重中正交剔除。', go: 'abliterate' },
      { t: 'Concept Cone', c: 'ablit', cn: '去审查', d: '多方向拒绝概念锥（Wollschläger et al., ICML 2025）：用 SVD 提取前 k 维正交拒绝基 Q，而非单一均值差向量。', go: 'abliterate' },
      { t: 'Biprojection', c: 'ablit', cn: '去审查', d: '双投影护智：提取拒绝方向前先正交减掉代码/数学/JSON 推理保护子空间，防止去审查伤及智力。', go: 'abliterate' },
      { t: 'Norm-Preserving wo_b', c: 'ablit', cn: '去审查', d: '仅修改 wo_b 并在正交剔除后逐列恢复原始 L2 范数（漂移 < 1e-4），维持精确正交的同时保护 mHC 动力学。', go: 'abliterate' },
      { t: 'Single Slab + FADV_DONTNEED', c: 'sys', cn: '算子与集群', d: '启动期单块连续 GPU 内存流式载入 .spkw 并每 256 MiB 驱逐 Linux 页缓存，彻底消除 GB10 统一内存双份占用。', go: 'containers' },
      { t: 'RadixPrefixCache', c: 'sys', cn: '算子与集群', d: '受 SGLang 启发的基数树前缀 KV 缓存，在 4-token 块边界快照恢复，实现多轮对话 10–50× TTFT 加速。', go: 'prefill' },
      { t: 'Segmented CUDA Graph', c: 'sys', cn: '算子与集群', d: '跨层折叠 hc_post 与 wo_a/wo_b，把 40 层 Decode 压成每层仅 2–3 次 CUDA Graph 启动，消除 CPU Launch 瓶颈。', go: 'decoding' },
      { t: 'PDL', c: 'sys', cn: '算子与集群', d: 'Blackwell/Hopper Programmatic Dependent Launch，允许后继 Kernel 在前驱结束前提前启动形成硬件流水重叠。', go: 'cuda-gb10' },
      { t: 'RoCE v2 Dual-Rail / Triangle', c: 'sys', cn: '算子与集群', d: 'ConnectX-7 200GbE 无交换机直连：2 机 400GbE 50/50 双轨条带化，3 机三角 1-RTT 互发 + 融合 GPU add3。', go: 'rdma' }
    ];

    const catLabels = { model: '模型架构', quant: '量化与格式', ablit: '去审查', sys: '算子与集群' };
    let activeCat = 'all';

    function render() {
      const q = (search.value || '').trim().toLowerCase();
      const filtered = terms.filter((item) => {
        if (activeCat !== 'all' && item.c !== activeCat) return false;
        if (!q) return true;
        return (item.t + ' ' + item.cn + ' ' + item.d).toLowerCase().includes(q);
      });
      countPill.textContent = `显示 ${filtered.length} / ${terms.length} 条`;
      tbody.innerHTML = filtered
        .map(
          (item) => `
        <tr>
          <td><code>${item.t}</code></td>
          <td><span class="pill">${catLabels[item.c]}</span></td>
          <td>${item.d}</td>
          <td><a class="btn" href="#${item.go}" style="padding:4px 9px;font-size:12px;">前往精读 →</a></td>
        </tr>`
        )
        .join('');
    }

    search.addEventListener('input', render);
    cats.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        cats.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activeCat = btn.dataset.cat;
        render();
      });
    });
    render();
  }

  function renderChapter(id) {
    const idx = chapters.findIndex((c) => c.id === id);
    const ch = idx >= 0 ? chapters[idx] : chapters[0];
    if (!ch) return;

    renderSidebar(ch.id);
    els.article.innerHTML = ch.html;
    buildToc();
    bindCopyButtons();
    bindInternalCards();

    // Activate interactive widgets if present in this chapter
    if (ch.id === 'engram') initEngramWidget();
    if (ch.id === 'containers') initContainerWidget();
    if (ch.id === 'quantizer') initEaqWidget();
    if (ch.id === 'abliterate') initAblitWidget();
    if (ch.id === 'prefill') initPrefillWidget();
    if (ch.id === 'decoding') initDecodingWidget();
    if (ch.id === 'csa2-mhc') initCsa2Widget();
    if (ch.id === 'rdma') initRdmaWidget();
    if (ch.id === 'dspark') initDsparkWidget();
    if (ch.id === 'cuda-gb10') initFpWidget();
    if (ch.id === 'memory-tuning') initMemWidget();
    if (ch.id === 'serving') initDsmlWidget();
    if (ch.id === 'glossary') initGlossaryWidget();

    // Footer prev / next + mark completed
    const prev = idx > 0 ? chapters[idx - 1] : null;
    const next = idx >= 0 && idx < chapters.length - 1 ? chapters[idx + 1] : null;
    const isDone = completed.has(ch.id);
    els.footer.innerHTML = `
      <div>
        ${
          ch.status === 'ready'
            ? `<button class="done-toggle ${isDone ? 'checked' : ''}" id="doneToggleBtn">${
                isDone ? '✓ 已读完本专题' : '○ 标记本专题为已读'
              }</button>`
            : '<span class="pill">该专题待补充，随时可继续扩展</span>'
        }
      </div>
      <div class="footer-nav">
        ${prev ? `<a class="btn" href="#${prev.id}">← ${prev.shortTitle}</a>` : ''}
        ${next ? `<a class="btn primary" href="#${next.id}">${next.shortTitle} →</a>` : ''}
      </div>
    `;

    const doneBtn = document.getElementById('doneToggleBtn');
    if (doneBtn) {
      doneBtn.addEventListener('click', () => {
        if (completed.has(ch.id)) completed.delete(ch.id);
        else completed.add(ch.id);
        saveCompleted();
        updateStudyBadge();
        renderChapter(ch.id);
      });
    }

    els.sidebar.classList.remove('open');
    window.scrollTo({ top: 0, behavior: 'instant' });
    document.title = `${ch.title} · spark-lang 源码导读站`;
    updateStudyBadge();
  }

  // Search
  function performSearch(q) {
    const query = q.trim().toLowerCase();
    if (!query) {
      els.searchResults.classList.add('hidden');
      return;
    }
    const hits = chapters.filter((ch) => {
      const hay = [ch.title, ch.summary, ...(ch.keywords || []), ch.html.replace(/<[^>]+>/g, ' ')]
        .join(' ')
        .toLowerCase();
      return hay.includes(query);
    });
    if (hits.length === 0) {
      els.searchResults.innerHTML = '<div class="search-item"><div class="search-item-sub">未找到匹配内容</div></div>';
    } else {
      els.searchResults.innerHTML = hits
        .map(
          (ch) => `
        <a class="search-item" href="#${ch.id}">
          <div class="search-item-title"><span>${ch.icon}</span><span>${ch.title}</span></div>
          <div class="search-item-sub">${ch.summary}</div>
        </a>`
        )
        .join('');
    }
    els.searchResults.classList.remove('hidden');
  }

  els.searchInput.addEventListener('input', (e) => performSearch(e.target.value));
  els.searchInput.addEventListener('focus', (e) => performSearch(e.target.value));
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-box')) els.searchResults.classList.add('hidden');
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && document.activeElement !== els.searchInput && document.activeElement.tagName !== 'INPUT') {
      e.preventDefault();
      els.searchInput.focus();
    } else if (e.key === 'Escape') {
      els.searchResults.classList.add('hidden');
      els.searchInput.blur();
    }
  });

  // Reading progress bar + active TOC highlight
  window.addEventListener('scroll', () => {
    const doc = document.documentElement;
    const scrollable = doc.scrollHeight - doc.clientHeight;
    const pct = scrollable > 0 ? Math.min(100, (doc.scrollTop / scrollable) * 100) : 0;
    els.progressBar.style.width = `${pct}%`;

    const headings = Array.from(els.article.querySelectorAll('h2[id], h3[id]'));
    let curId = headings[0]?.id || '';
    for (const h of headings) {
      if (h.getBoundingClientRect().top <= 110) curId = h.id;
    }
    els.toc.querySelectorAll('a[data-target]').forEach((a) => {
      a.classList.toggle('active', a.dataset.target === curId);
    });
  });

  function routeFromHash() {
    const id = (location.hash || '#outline').replace(/^#/, '');
    els.searchResults.classList.add('hidden');
    renderChapter(id);
  }

  window.addEventListener('hashchange', routeFromHash);
  routeFromHash();
})();
