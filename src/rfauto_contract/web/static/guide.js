/* rfauto · Contract v2.0.0 — 6-Step Interactive Spotlight Walkthrough */

const GUIDE_FALLBACK = {
  guide_kicker: { zh: "交互式新手导览", en: "Interactive Walkthrough" },
  guide_prev: { zh: "上一步", en: "Back" },
  guide_next: { zh: "下一步", en: "Next" },
  guide_done: { zh: "完成", en: "Done" },
  guide_skip: { zh: "关闭", en: "Close" },
  guide_try: { zh: "试一试", en: "Try it" },
  guide_kbd_hint: { zh: "← / → 翻步 · Esc 关闭", en: "← / → Step · Esc Close" },
  guide_s1_t: { zh: "1. 顶栏 5 步射频闭环", en: "1. 5-Step RF Workflow Rail" },
  guide_s1_d: {
    zh: "顶栏按工程顺序排布：总览 → ① 体检 → ② 极限 → ③ 对比 → ④ 契约。",
    en: "Follow the loop: Home, Inspect, Bounds, Compare, and Contract.",
  },
  guide_s2_t: { zh: "2. 真实开源样本实时分屏预览", en: "2. Live-Preview Real Specimens" },
  guide_s2_d: {
    zh: "首页展示真实开源 S 参数波形。点「试一试」立即载入 BFU520 进入体检台。",
    en: "Click Try it to load NXP BFU520 straight into the VNA inspector.",
  },
  guide_s3_t: { zh: "3. 单文件 VNA 体检台与新工具", en: "3. VNA Deck & Matrix Tools" },
  guide_s3_d: {
    zh: "支持分屏 S 参数、记忆迹线叠加、Smith 点击探针、S 矩阵网格与 L 型匹配。",
    en: "Split S-plots, memory overlay, Smith probe, S-matrix grid, and L-match.",
  },
  guide_s4_t: { zh: "4. 右侧仪器检视器", en: "4. Right Instrument Inspector" },
  guide_s4_d: {
    zh: "实时展示无源/互易/因果 LED 灯、Marker 差值与离线 HTML/YAML 报告导出。",
    en: "Live passivity/reciprocity/causality LEDs, markers, and offline exports.",
  },
  guide_s5_t: { zh: "5. 41 条物理极限与 27 条权衡曲线", en: "5. 41 Bounds & 27 Pareto Curves" },
  guide_s5_d: {
    zh: "左侧检索全部 41 条规则，右侧动态绘制 Pareto 曲线与级联链路瀑布图。",
    en: "Browse all 41 rules with live Pareto curves and cascade waterfall plots.",
  },
  guide_s6_t: { zh: "6. 演示/本地样本库、YAML 契约与裁判自检", en: "6. Specimens, YAML & Self-Test" },
  guide_s6_d: {
    zh: "一键运行 6 项正反物理对照自检，浏览内置 3 个演示或本地样本库与 20 工艺角良率。",
    en: "Run 6-control referee self-test, browse 3 demo presets or local files, and check PVT yield.",
  },
};

export function createSpotlightGuide(hooks) {
  function gText(key) {
    const val = hooks.t(key);
    if (val && val !== key) return val;
    const fb = GUIDE_FALLBACK[key];
    if (!fb) return key;
    const lang = document.documentElement.lang === "en" ? "en" : "zh";
    return fb[lang] || fb.zh || key;
  }
  const layer = document.getElementById("guideLayer");
  const ring = document.getElementById("guideRing");
  const card = document.getElementById("guideCard");
  const kickerEl = document.getElementById("guideKicker");
  const progressFill = document.getElementById("guideProgressFill");
  const titleEl = document.getElementById("guideTitle");
  const descEl = document.getElementById("guideDesc");
  const dotsEl = document.getElementById("guideDots");
  const kbdHintEl = document.getElementById("guideKbdHint");
  const closeBtn = document.getElementById("guideCloseBtn");
  const tryBtn = document.getElementById("guideTryBtn");
  const prevBtn = document.getElementById("guidePrevBtn");
  const nextBtn = document.getElementById("guideNextBtn");

  const steps = [
    {
      ws: "home",
      target: "#nxRail",
      tk: "guide_s1_t",
      dk: "guide_s1_d",
      tryAct: () => hooks.goWs("home"),
    },
    {
      ws: "home",
      target: "#homeShowcase",
      tk: "guide_s2_t",
      dk: "guide_s2_d",
      tryAct: () => hooks.loadSample("BFU520_05V0_010mA_NF_SP.s2p", "vna_measurement"),
    },
    {
      ws: "inspect",
      target: "#inspectDeck",
      tk: "guide_s3_t",
      dk: "guide_s3_d",
      ensure: () => hooks.ensureInspectLoaded(),
      tryAct: () => hooks.showInspectSmatrix(),
    },
    {
      ws: "inspect",
      target: "#nxInspector",
      tk: "guide_s4_t",
      dk: "guide_s4_d",
      expandInspector: true,
      ensure: () => hooks.ensureInspectLoaded(),
      tryAct: () => hooks.setInspectorExpanded(true),
    },
    {
      ws: "bounds",
      target: "#boundsStudio",
      tk: "guide_s5_t",
      dk: "guide_s5_d",
      tryAct: () => hooks.jumpBound("doherty_backoff_efficiency"),
    },
    {
      ws: "contract",
      target: "#selfTestCard",
      tk: "guide_s6_t",
      dk: "guide_s6_d",
      tryAct: () => hooks.runSelfTest(),
    },
  ];

  let open = false;
  let idx = 0;
  let savedInspCollapsed = true;
  let settleTimer = null;

  function place() {
    if (!open) return;
    const step = steps[idx];
    const el = document.querySelector(step.target);
    const pad = 6;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const cw = Math.min(390, vw - 24);
    const ch = card.offsetHeight || 208;

    if (el) {
      el.scrollIntoView({ block: "nearest", inline: "nearest" });
      const raw = el.getBoundingClientRect();
      if (raw.width > 4 && raw.height > 4) {
        // Clamp ring cleanly inside viewport so tall panels never clip or push card off-screen
        const rLeft = Math.max(6, raw.left - pad);
        const rTop = Math.max(6, raw.top - pad);
        const rRight = Math.min(vw - 6, raw.right + pad);
        const rBottom = Math.min(vh - 6, raw.bottom + pad);
        const rW = Math.max(24, rRight - rLeft);
        const rH = Math.max(24, rBottom - rTop);

        ring.style.display = "block";
        ring.style.left = `${rLeft}px`;
        ring.style.top = `${rTop}px`;
        ring.style.width = `${rW}px`;
        ring.style.height = `${rH}px`;

        // Choose largest non-occluding quadrant
        const spaceBelow = vh - rBottom - 16;
        const spaceAbove = rTop - 16;
        const spaceLeft = rLeft - 16;
        let left = rLeft;
        let top = rBottom + 14;

        if (step.expandInspector && spaceLeft >= cw) {
          left = rLeft - cw - 16;
          top = Math.max(96, Math.min(vh - ch - 16, rTop + 12));
        } else if (spaceBelow >= ch) {
          left = Math.max(12, Math.min(vw - cw - 12, rLeft));
          top = rBottom + 14;
        } else if (spaceAbove >= ch) {
          left = Math.max(12, Math.min(vw - cw - 12, rLeft));
          top = Math.max(12, rTop - ch - 14);
        } else if (spaceLeft >= cw) {
          left = rLeft - cw - 16;
          top = Math.max(96, Math.min(vh - ch - 16, rTop));
        } else {
          // Tall full-width target: dock neatly at bottom-right away from main controls
          left = Math.max(12, vw - cw - 20);
          top = Math.max(12, vh - ch - 20);
        }

        card.style.left = `${left}px`;
        card.style.top = `${top}px`;
        return;
      }
    }
    ring.style.display = "none";
    card.style.left = `${Math.max(12, (vw - cw) / 2)}px`;
    card.style.top = `${Math.max(96, (vh - ch) / 2)}px`;
  }

  function schedulePlace() {
    requestAnimationFrame(() => requestAnimationFrame(place));
    clearTimeout(settleTimer);
    settleTimer = setTimeout(place, 240);
  }

  async function render() {
    if (!open) return;
    const step = steps[idx];
    hooks.goWs(step.ws);
    if (hooks.setInspectorExpanded) {
      hooks.setInspectorExpanded(Boolean(step.expandInspector));
    }
    if (step.ensure) await step.ensure();

    kickerEl.textContent = `${gText("guide_kicker")} · ${idx + 1} / ${steps.length}`;
    if (progressFill) {
      progressFill.style.width = `${(((idx + 1) / steps.length) * 100).toFixed(1)}%`;
    }
    titleEl.textContent = gText(step.tk);
    descEl.textContent = gText(step.dk);
    if (kbdHintEl) kbdHintEl.textContent = gText("guide_kbd_hint");
    closeBtn.textContent = gText("guide_skip");
    tryBtn.textContent = gText("guide_try");
    prevBtn.textContent = gText("guide_prev");
    prevBtn.disabled = idx === 0;
    nextBtn.textContent = idx === steps.length - 1 ? gText("guide_done") : gText("guide_next");
    dotsEl.innerHTML = "";
    steps.forEach((_, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "guide-dot" + (i === idx ? " is-active" : i < idx ? " is-done" : "");
      b.textContent = String(i + 1);
      b.onclick = () => {
        idx = i;
        render();
      };
      dotsEl.appendChild(b);
    });
    schedulePlace();
  }

  function show(startIdx = 0) {
    if (!open && hooks.getInspectorCollapsed) {
      savedInspCollapsed = Boolean(hooks.getInspectorCollapsed());
    }
    idx = Math.max(0, Math.min(steps.length - 1, startIdx));
    open = true;
    layer.hidden = false;
    render();
    card.focus();
  }

  function hide() {
    if (!open) return;
    open = false;
    clearTimeout(settleTimer);
    layer.hidden = true;
    if (hooks.setInspectorExpanded) {
      hooks.setInspectorExpanded(!savedInspCollapsed);
    }
  }

  closeBtn.onclick = hide;
  prevBtn.onclick = () => {
    if (idx > 0) {
      idx -= 1;
      render();
    }
  };
  nextBtn.onclick = () => {
    if (idx < steps.length - 1) {
      idx += 1;
      render();
    } else hide();
  };
  tryBtn.onclick = async () => {
    const act = steps[idx].tryAct;
    if (!act) return;
    tryBtn.disabled = true;
    try {
      await act();
    } finally {
      tryBtn.disabled = false;
      schedulePlace();
    }
  };
  window.addEventListener("resize", place);
  window.addEventListener("scroll", place, { passive: true });
  document.addEventListener("keydown", (e) => {
    if (!open) return;
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "Escape") {
      hide();
    } else if (e.key === "ArrowRight" && idx < steps.length - 1) {
      e.preventDefault();
      idx += 1;
      render();
    } else if (e.key === "ArrowLeft" && idx > 0) {
      e.preventDefault();
      idx -= 1;
      render();
    }
  });

  return {
    show,
    start: () => show(0),
    hide,
    toggle: () => (open ? hide() : show(0)),
    refresh: render,
    isOpen: () => open,
  };
}
