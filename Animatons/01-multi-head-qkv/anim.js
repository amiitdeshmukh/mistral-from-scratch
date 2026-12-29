(() => {
  const canvas = document.getElementById('stage');
  const ctx = canvas.getContext('2d');
  const captionEl = document.getElementById('caption');
  const btnPlay = document.getElementById('btn-play');
  const btnPrev = document.getElementById('btn-prev');
  const btnNext = document.getElementById('btn-next');
  const btnReplay = document.getElementById('btn-replay');
  const speedSlider = document.getElementById('speed');
  const speedVal = document.getElementById('speed-val');
  const pills = Array.from(document.querySelectorAll('.pill'));

  const W = 960;
  const H = 540;
  const DPR = window.devicePixelRatio || 1;
  canvas.width = W * DPR;
  canvas.height = H * DPR;
  ctx.scale(DPR, DPR);

  const COLORS = {
    q: '#38bdf8',
    k: '#f59e0b',
    v: '#34d399',
    accent: '#a78bfa',
    danger: '#f87171',
    text: '#f8fafc',
    muted: '#94a3b8',
    card: '#131d31',
    border: '#2b3b59',
    heads: ['#38bdf8', '#818cf8', '#c084fc', '#34d399']
  };

  const TOKENS = [
    { word: 'The',     pos: 0, weight: 0.05, masked: false, color: '#64748b' },
    { word: 'cat',     pos: 1, weight: 0.72, masked: false, color: '#f59e0b' },
    { word: 'sat',     pos: 2, weight: 0.08, masked: false, color: '#818cf8' },
    { word: 'on',      pos: 3, weight: 0.05, masked: false, color: '#64748b' },
    { word: 'it',      pos: 4, weight: 0.10, masked: false, color: '#38bdf8', isQuery: true },
    { word: 'quietly', pos: 5, weight: 0.00, masked: true,  color: '#475569' }
  ];

  const SCENE_DURATIONS = [6.5, 7.0, 9.0, 9.0];
  let currentScene = 0;
  let sceneTime = 0;
  let playing = true;
  let speed = 1.0;
  let lastTs = performance.now();

  /* ---------- MATH HELPERS ---------- */
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, t) => a + (b - a) * t;
  const easeOutCubic = t => 1 - Math.pow(1 - clamp(t, 0, 1), 3);
  const easeInOut = t => {
    const c = clamp(t, 0, 1);
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  };
  const seg = (t, start, dur) => clamp((t - start) / dur, 0, 1);

  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
  }

  function drawGlowCircle(x, y, r, color, alpha = 1) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.shadowColor = color;
    ctx.shadowBlur = 18;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  function drawVectorCells(x, y, w, h, count, color, alpha = 1, glow = false) {
    ctx.save();
    ctx.globalAlpha = alpha;
    if (glow) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 14;
    }
    const gap = 2;
    const cellW = (w - gap * (count - 1)) / count;
    for (let i = 0; i < count; i++) {
      const shade = 0.55 + 0.45 * Math.sin(i * 1.9 + 0.8);
      ctx.fillStyle = color;
      ctx.globalAlpha = alpha * shade;
      roundRect(x + i * (cellW + gap), y, Math.max(2, cellW), h, 3);
      ctx.fill();
    }
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    roundRect(x - 2, y - 2, w + 4, h + 4, 6);
    ctx.stroke();
    ctx.restore();
  }

  function drawGridBg() {
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)';
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 48) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 0; y < H; y += 48) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
    ctx.restore();
  }

  /* ================================================================
     SCENE 0: SPLIT 4,096 VECTOR INTO 32 HEADS × 128
     ================================================================ */
  function drawScene0(t) {
    const splitP = easeInOut(seg(t, 1.5, 2.0));
    const labelsP = easeOutCubic(seg(t, 3.6, 1.0));

    if (t < 1.5) {
      captionEl.textContent = '1 token arrives as a single vector of dim = 4,096 numbers';
    } else if (t < 3.6) {
      captionEl.textContent = 'Multi-Head Attention slices 4,096 into 32 parallel heads of 128 numbers each';
    } else {
      captionEl.textContent = '32 heads × 128 head_dim = 4,096 — each head looks for a different pattern in parallel!';
    }

    // Header badge
    ctx.fillStyle = COLORS.muted;
    ctx.font = '600 13px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('TOKEN EMBEDDING: "it"', W / 2, 56);

    // 4 visual slices representing Head 0, Head 1, Head 2, ... Head 31
    const sliceW = 165;
    const totalJoinedW = sliceW * 4;
    const startJoinedX = (W - totalJoinedW) / 2;
    const joinedY = 120;

    const laneTargets = [
      { x: 75,  y: 280, name: 'Head 0',  role: 'Pronouns ("it" → "cat")', col: COLORS.heads[0] },
      { x: 290, y: 280, name: 'Head 1',  role: 'Subject → Verb',          col: COLORS.heads[1] },
      { x: 505, y: 280, name: 'Head 2',  role: 'Nearby Context',          col: COLORS.heads[2] },
      { x: 720, y: 280, name: 'Head 31', role: '... 32 heads total',      col: COLORS.heads[3] }
    ];

    // Top ghost outline of original 4096 bar
    ctx.save();
    ctx.globalAlpha = lerp(1, 0.25, splitP);
    ctx.strokeStyle = '#64748b';
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 1.5;
    roundRect(startJoinedX - 6, joinedY - 6, totalJoinedW + 12, 46, 10);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = COLORS.text;
    ctx.font = '700 14px -apple-system, sans-serif';
    ctx.fillText('dim = 4,096', W / 2, joinedY - 16);
    ctx.restore();

    // Cut lines flash right before splitting
    const cutFlash = Math.sin(seg(t, 1.0, 0.6) * Math.PI);
    if (cutFlash > 0.01) {
      ctx.save();
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 2.5;
      ctx.globalAlpha = cutFlash;
      for (let i = 1; i < 4; i++) {
        const cx = startJoinedX + i * sliceW;
        ctx.beginPath();
        ctx.moveTo(cx, joinedY - 16);
        ctx.lineTo(cx, joinedY + 50);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Animated moving slices
    laneTargets.forEach((lane, i) => {
      const fromX = startJoinedX + i * sliceW + 4;
      const x = lerp(fromX, lane.x, splitP);
      const y = lerp(joinedY, lane.y, splitP);
      const w = lerp(sliceW - 8, 165, splitP);

      // Motion trail line
      if (splitP > 0.05) {
        ctx.save();
        ctx.strokeStyle = lane.col;
        ctx.globalAlpha = 0.25 * splitP;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(fromX + w / 2, joinedY + 34);
        ctx.bezierCurveTo(fromX + w / 2, joinedY + 110, x + w / 2, y - 80, x + w / 2, y);
        ctx.stroke();
        ctx.restore();
      }

      drawVectorCells(x, y, w, 34, 8, lane.col, 1, splitP > 0.5);

      // Lane card & labels
      if (labelsP > 0.01) {
        ctx.save();
        ctx.globalAlpha = labelsP;
        ctx.fillStyle = lane.col;
        ctx.font = '700 15px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(lane.name, x + w / 2, y + 62);

        ctx.fillStyle = COLORS.text;
        ctx.font = '600 12px monospace';
        ctx.fillText('head_dim = 128', x + w / 2, y + 84);

        ctx.fillStyle = COLORS.muted;
        ctx.font = '500 12px -apple-system, sans-serif';
        ctx.fillText(lane.role, x + w / 2, y + 106);
        ctx.restore();
      }
    });

    // Dots between Head 2 and Head 31
    if (labelsP > 0.1) {
      ctx.save();
      ctx.globalAlpha = labelsP;
      ctx.fillStyle = COLORS.muted;
      ctx.font = '700 22px -apple-system, sans-serif';
      ctx.fillText('···', 694, 304);

      // Equation pill
      roundRect(W / 2 - 190, 425, 380, 40, 20);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = COLORS.text;
      ctx.font = '700 14px monospace';
      ctx.fillText('n_heads (32) × head_dim (128) = dim (4096)', W / 2, 450);
      ctx.restore();
    }
  }

  /* ================================================================
     SCENE 1: TOKENS SPAWN Q, K, V + CAUSAL WALL DROPS
     ================================================================ */
  function getTokenX(idx) {
    return 105 + idx * 150;
  }

  function drawScene1(t) {
    const qkvP = easeOutCubic(seg(t, 1.0, 2.0));
    const wallP = easeOutCubic(seg(t, 4.0, 1.2));

    if (t < 1.2) {
      captionEl.textContent = 'Inside Head 0: our 6 tokens sit in sequence order';
    } else if (t < 4.0) {
      captionEl.textContent = 'Each token creates 3 vectors: Query (search), Key (tag), Value (meaning)';
    } else {
      captionEl.textContent = 'Causal Mask: token "it" CANNOT peek at future token "quietly"!';
    }

    const baseY = 125;

    // Legend top
    const legendItems = [
      { label: 'Q = Query ("What I want")', col: COLORS.q, x: 160 },
      { label: 'K = Key ("What I am")',     col: COLORS.k, x: 460 },
      { label: 'V = Value ("My meaning")',  col: COLORS.v, x: 760 }
    ];
    legendItems.forEach(item => {
      ctx.save();
      ctx.globalAlpha = qkvP;
      drawGlowCircle(item.x - 86, 44, 6, item.col, qkvP);
      ctx.fillStyle = COLORS.text;
      ctx.font = '600 13px -apple-system, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(item.label, item.x - 72, 49);
      ctx.restore();
    });

    TOKENS.forEach((tok, idx) => {
      const cx = getTokenX(idx);
      const dimmed = tok.masked && wallP > 0.1 ? lerp(1, 0.25, wallP) : 1;

      ctx.save();
      ctx.globalAlpha = dimmed;

      // Token box
      roundRect(cx - 52, baseY - 26, 104, 52, 12);
      ctx.fillStyle = COLORS.card;
      ctx.fill();
      ctx.strokeStyle = tok.isQuery ? COLORS.q : COLORS.border;
      ctx.lineWidth = tok.isQuery ? 2.5 : 1.5;
      ctx.stroke();

      ctx.fillStyle = COLORS.muted;
      ctx.font = '600 10px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`pos ${tok.pos}`, cx, baseY - 10);

      ctx.fillStyle = COLORS.text;
      ctx.font = '700 17px -apple-system, sans-serif';
      ctx.fillText(`"${tok.word}"`, cx, baseY + 13);

      // Spawned Q, K, V mini vectors flying downward from each token
      const rows = [
        { tag: 'Q', col: COLORS.q, targetY: 225 },
        { tag: 'K', col: COLORS.k, targetY: 295 },
        { tag: 'V', col: COLORS.v, targetY: 365 }
      ];

      rows.forEach((r, ri) => {
        const delayP = easeOutCubic(seg(t, 1.0 + ri * 0.45, 1.1));
        if (delayP <= 0.01) return;
        const y = lerp(baseY + 26, r.targetY, delayP);

        // Connector line
        ctx.strokeStyle = r.col;
        ctx.globalAlpha = dimmed * 0.28 * delayP;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(cx, baseY + 26);
        ctx.lineTo(cx, y);
        ctx.stroke();

        // Vector strip
        drawVectorCells(cx - 34, y, 68, 20, 5, r.col, dimmed * delayP, tok.isQuery && r.tag === 'Q');

        // Tag pill
        ctx.globalAlpha = dimmed * delayP;
        ctx.fillStyle = r.col;
        ctx.font = '800 11px monospace';
        ctx.fillText(r.tag, cx - 46, y + 14);
      });

      ctx.restore();
    });

    // Causal Mask Wall dropping between pos 4 ("it") and pos 5 ("quietly")
    if (wallP > 0.01) {
      const wallX = (getTokenX(4) + getTokenX(5)) / 2;
      const wallTop = 78;
      const wallH = lerp(0, 345, wallP);

      ctx.save();
      ctx.strokeStyle = COLORS.danger;
      ctx.lineWidth = 3;
      ctx.setLineDash([8, 6]);
      ctx.shadowColor = COLORS.danger;
      ctx.shadowBlur = 14;
      ctx.beginPath();
      ctx.moveTo(wallX, wallTop);
      ctx.lineTo(wallX, wallTop + wallH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Red "FUTURE BLOCKED" badge
      if (wallP > 0.6) {
        const a = seg(wallP, 0.6, 0.4);
        ctx.globalAlpha = a;
        roundRect(getTokenX(5) - 56, 235, 112, 46, 10);
        ctx.fillStyle = 'rgba(248, 113, 113, 0.18)';
        ctx.fill();
        ctx.strokeStyle = COLORS.danger;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = COLORS.danger;
        ctx.font = '800 11px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('CAUSAL MASK', getTokenX(5), 255);
        ctx.fillText('-∞ score', getTokenX(5), 271);
      }
      ctx.restore();
    }
  }

  /* ================================================================
     SCENE 2: QUERY ORB FLIES TO EACH KEY → DOT PRODUCT → SOFTMAX ARCS
     ================================================================ */
  function drawScene2(t) {
    const queryX = getTokenX(4);
    const tokenY = 365;
    const keyY = 295;

    if (t < 5.5) {
      captionEl.textContent = '"it" sends its Query (Q) to compare against every earlier Key (K)...';
    } else {
      captionEl.textContent = 'Softmax turns match scores into percentages — "cat" wins with 72% attention!';
    }

    // Causal wall
    const wallX = (getTokenX(4) + getTokenX(5)) / 2;
    ctx.save();
    ctx.strokeStyle = 'rgba(248, 113, 113, 0.55)';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(wallX, 90);
    ctx.lineTo(wallX, 430);
    ctx.stroke();
    ctx.restore();

    // Draw tokens & Key strips
    TOKENS.forEach((tok, idx) => {
      const cx = getTokenX(idx);
      const alpha = tok.masked ? 0.25 : 1;

      ctx.save();
      ctx.globalAlpha = alpha;
      roundRect(cx - 50, tokenY, 100, 48, 11);
      ctx.fillStyle = COLORS.card;
      ctx.fill();
      ctx.strokeStyle = tok.isQuery ? COLORS.q : (tok.pos === 1 && t > 2.1 ? COLORS.k : COLORS.border);
      ctx.lineWidth = tok.isQuery || (tok.pos === 1 && t > 2.1) ? 2.5 : 1.5;
      ctx.stroke();

      ctx.fillStyle = COLORS.text;
      ctx.font = '700 16px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`"${tok.word}"`, cx, tokenY + 29);

      if (!tok.masked) {
        drawVectorCells(cx - 32, keyY, 64, 18, 5, COLORS.k, 1, false);
        ctx.fillStyle = COLORS.k;
        ctx.font = '700 11px monospace';
        ctx.fillText('K', cx, keyY - 8);
      }
      ctx.restore();
    });

    // Query vector on "it"
    drawVectorCells(queryX - 32, tokenY + 60, 64, 18, 5, COLORS.q, 1, true);
    ctx.fillStyle = COLORS.q;
    ctx.font = '800 11px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Q("it")', queryX, tokenY + 95);

    // Sequential scan: 0..4
    for (let i = 0; i <= 4; i++) {
      const scanStart = 0.4 + i * 1.0;
      const flyP = easeInOut(seg(t, scanStart, 0.55));
      const hitP = easeOutCubic(seg(t, scanStart + 0.5, 0.5));
      const tok = TOKENS[i];
      const tx = getTokenX(i);

      // Flying Q orb during its visit window
      if (t >= scanStart && t <= scanStart + 0.65) {
        const ctrlX = (queryX + tx) / 2;
        const ctrlY = 120 - (4 - i) * 18;
        const u = flyP;
        const ox = (1 - u) * (1 - u) * queryX + 2 * (1 - u) * u * ctrlX + u * u * tx;
        const oy = (1 - u) * (1 - u) * (keyY - 12) + 2 * (1 - u) * u * ctrlY + u * u * (keyY + 9);
        drawGlowCircle(ox, oy, 9, COLORS.q, 1);
      }

      // After impact: glowing attention arc + score meter
      if (hitP > 0.01) {
        const isWinner = i === 1;
        const arcH = 140 + (4 - i) * 24;
        const ctrlX = (queryX + tx) / 2;
        const ctrlY = keyY - arcH;

        ctx.save();
        ctx.strokeStyle = isWinner ? COLORS.k : COLORS.q;
        ctx.lineWidth = lerp(1.5, 10, tok.weight) * hitP;
        ctx.globalAlpha = (isWinner ? 0.95 : 0.35 + tok.weight) * hitP;
        if (isWinner) {
          ctx.shadowColor = COLORS.k;
          ctx.shadowBlur = 20;
        }
        ctx.beginPath();
        ctx.moveTo(queryX, keyY - 14);
        ctx.quadraticCurveTo(ctrlX, ctrlY, tx, keyY - 14);
        ctx.stroke();
        ctx.restore();

        // Spark ring right on hit
        const sparkP = seg(t, scanStart + 0.52, 0.45);
        if (sparkP > 0 && sparkP < 1) {
          ctx.save();
          ctx.strokeStyle = isWinner ? COLORS.k : COLORS.q;
          ctx.lineWidth = 2.5;
          ctx.globalAlpha = 1 - sparkP;
          ctx.beginPath();
          ctx.arc(tx, keyY + 9, lerp(8, isWinner ? 42 : 24, sparkP), 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        // Percentage pill above each Key
        const pct = Math.round(tok.weight * 100);
        ctx.save();
        ctx.globalAlpha = hitP;
        roundRect(tx - 28, keyY - 46, 56, 24, 12);
        ctx.fillStyle = isWinner ? 'rgba(245, 158, 11, 0.25)' : 'rgba(56, 189, 248, 0.14)';
        ctx.fill();
        ctx.strokeStyle = isWinner ? COLORS.k : COLORS.q;
        ctx.lineWidth = isWinner ? 2 : 1;
        ctx.stroke();

        ctx.fillStyle = isWinner ? '#fde68a' : COLORS.text;
        ctx.font = isWinner ? '800 13px monospace' : '700 12px monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`${pct}%`, tx, keyY - 30);
        ctx.restore();
      }
    }
  }

  /* ================================================================
     SCENE 3: VALUE PARTICLES POUR INTO "it" & HEADS MERGE BACK
     ================================================================ */
  function drawScene3(t) {
    const pourP = seg(t, 0.3, 4.4);
    const blendP = easeInOut(seg(t, 1.5, 2.8));
    const mergeP = easeInOut(seg(t, 5.2, 2.2));

    if (t < 4.8) {
      captionEl.textContent = 'Value (V) streams pour along the attention beams — 72% from "cat" flows into "it"!';
    } else {
      captionEl.textContent = 'All 32 heads concatenate back together (32 × 128 → 4,096) for the next step!';
    }

    const queryX = getTokenX(4);
    const tokenY = 230;

    // Fade top attention view gently when merging heads at bottom
    const topAlpha = lerp(1, 0.35, mergeP);

    ctx.save();
    ctx.globalAlpha = topAlpha;

    // Arcs + flowing emerald Value particles
    for (let i = 0; i <= 4; i++) {
      const tok = TOKENS[i];
      const tx = getTokenX(i);
      const isWinner = i === 1;
      const ctrlX = (queryX + tx) / 2;
      const ctrlY = tokenY - (100 + (4 - i) * 20);

      // Arc track
      ctx.save();
      ctx.strokeStyle = isWinner ? COLORS.v : 'rgba(52, 211, 153, 0.35)';
      ctx.lineWidth = lerp(1.5, 8, tok.weight);
      ctx.globalAlpha = topAlpha * (isWinner ? 0.75 : 0.28);
      ctx.beginPath();
      ctx.moveTo(tx, tokenY - 12);
      ctx.quadraticCurveTo(ctrlX, ctrlY, queryX, tokenY - 12);
      ctx.stroke();
      ctx.restore();

      // Flowing V particles (proportional count!)
      const particleCount = isWinner ? 14 : 2;
      for (let p = 0; p < particleCount; p++) {
        const u = ((t * 0.65) + p / particleCount) % 1;
        const px = (1 - u) * (1 - u) * tx + 2 * (1 - u) * u * ctrlX + u * u * queryX;
        const py = (1 - u) * (1 - u) * (tokenY - 12) + 2 * (1 - u) * u * ctrlY + u * u * (tokenY - 12);
        drawGlowCircle(px, py, isWinner ? 5.5 : 3.2, isWinner ? '#34d399' : '#6ee7b7', topAlpha * (0.4 + 0.6 * Math.sin(u * Math.PI)));
      }

      // Token box
      roundRect(tx - 48, tokenY, 96, 48, 11);
      ctx.fillStyle = COLORS.card;
      ctx.fill();

      // Blend "it" border/fill toward "cat"'s amber/emerald glow!
      if (tok.isQuery) {
        const r = Math.round(lerp(56, 245, blendP));
        const g = Math.round(lerp(189, 158, blendP));
        const b = Math.round(lerp(248, 11, blendP));
        ctx.strokeStyle = `rgb(${r},${g},${b})`;
        ctx.lineWidth = 3;
        ctx.shadowColor = `rgb(${r},${g},${b})`;
        ctx.shadowBlur = 16 * blendP;
      } else {
        ctx.strokeStyle = isWinner ? COLORS.v : COLORS.border;
        ctx.lineWidth = isWinner ? 2.5 : 1.5;
      }
      ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = COLORS.text;
      ctx.font = '700 15px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`"${tok.word}"`, tx, tokenY + 28);

      if (tok.isQuery && blendP > 0.3) {
        ctx.fillStyle = '#fde68a';
        ctx.font = '700 11px -apple-system, sans-serif';
        ctx.fillText('now means "cat"!', tx, tokenY + 66);
      } else if (isWinner) {
        ctx.fillStyle = COLORS.v;
        ctx.font = '700 11px monospace';
        ctx.fillText('72% V →', tx, tokenY + 66);
      }
    }
    ctx.restore();

    // Bottom: 32 Head outputs flying back together into 1 × 4096 vector!
    if (t > 4.6) {
      const appear = easeOutCubic(seg(t, 4.6, 0.6));
      const sliceW = 155;
      const joinedStartX = (W - sliceW * 4) / 2;
      const mergeY = 405;
      const spreadXs = [75, 290, 505, 720];

      ctx.save();
      ctx.globalAlpha = appear;
      ctx.fillStyle = COLORS.muted;
      ctx.font = '700 12px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(mergeP > 0.85 ? 'CONCATENATED OUTPUT: dim = 4,096' : 'MERGING ALL 32 HEAD OUTPUTS (each 128)...', W / 2, mergeY - 18);

      spreadXs.forEach((sx, i) => {
        const x = lerp(sx, joinedStartX + i * sliceW + 2, mergeP);
        drawVectorCells(x, mergeY, sliceW - 4, 34, 7, COLORS.heads[i], appear, mergeP > 0.85);
      });
      ctx.restore();
    }
  }

  /* ---------- LOOP & CONTROLS ---------- */
  function setScene(idx) {
    currentScene = (idx + 4) % 4;
    sceneTime = 0;
    pills.forEach((p, i) => p.classList.toggle('active', i === currentScene));
  }

  function frame(ts) {
    const dt = Math.min(0.05, (ts - lastTs) / 1000) * speed;
    lastTs = ts;

    if (playing) {
      sceneTime += dt;
      if (sceneTime >= SCENE_DURATIONS[currentScene]) {
        setScene(currentScene + 1);
      }
    }

    ctx.clearRect(0, 0, W, H);
    drawGridBg();

    if (currentScene === 0) drawScene0(sceneTime);
    else if (currentScene === 1) drawScene1(sceneTime);
    else if (currentScene === 2) drawScene2(sceneTime);
    else drawScene3(sceneTime);

    // Subtle progress bar at top of canvas
    const prog = clamp(sceneTime / SCENE_DURATIONS[currentScene], 0, 1);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.75)';
    ctx.fillRect(0, 0, W * prog, 3);

    requestAnimationFrame(frame);
  }

  btnPlay.onclick = () => {
    playing = !playing;
    btnPlay.textContent = playing ? '⏸ Pause' : '▶ Play';
  };
  btnPrev.onclick = () => setScene(currentScene - 1);
  btnNext.onclick = () => setScene(currentScene + 1);
  btnReplay.onclick = () => { sceneTime = 0; };
  speedSlider.oninput = () => {
    speed = parseFloat(speedSlider.value);
    speedVal.textContent = `${speed.toFixed(1)}×`;
  };
  pills.forEach(p => {
    p.onclick = () => setScene(parseInt(p.dataset.scene, 10));
  });

  requestAnimationFrame(frame);
})();
